"""Label-free subset evaluation, independent of selection and stopping rules.

The reported error is the *squared* relative feature reconstruction error, or
equivalently the relative trace of the unregularized Nyström residual. It is
not a prediction error. Numerical rank tolerances are separate from a user's
scientific stopping tolerance.
"""

import operator
from collections.abc import Iterable

import torch

from .kernel import FeatureKernelMatrix, KernelMatrix


def _integer(value, name: str) -> int:
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    return result


def _pool_size(n_total: int, n_pool: int | None) -> int:
    n_pool = n_total if n_pool is None else _integer(n_pool, "n_pool")
    if not 0 <= n_pool <= n_total:
        raise ValueError("n_pool must be between zero and the number of structures.")
    return n_pool


def _indices(values: Iterable[int], n_total: int) -> list[int]:
    result = []
    for value in values:
        index = _integer(value, "index")
        if not 0 <= index < n_total:
            raise ValueError("index is outside the kernel/feature matrix.")
        result.append(index)
    return list(dict.fromkeys(result))


class ProjectionResidual:
    """Incrementally evaluate any sequence of structure indices.

    Only kernel columns are requested. Float64 Cholesky factors grow in blocks
    of ``block_size`` rows, requiring O(N r) storage at numerical rank r rather
    than preallocating an N by N kernel. An update costs O(N r), excluding the
    kernel column; callers can supply an already computed column for reuse.

    ``n_pool`` limits the error numerator and denominator to the first pool
    entries. All entries can still be selected, allowing a training-set tail
    to condition the projection before selecting new pool structures. The
    denominator always remains the original, unconditioned pool trace.

    Kernels must be finite and PSD. Checks detect violations encountered in
    accessed columns, not certify an entire matrix without evaluating it.
    For linear kernels exposing explicit ``features`` or FeatureKernelMatrix,
    near dependent pivots switch to a stable feature-space QR backend. It uses
    a one-time selected-row SVD followed by incremental reorthogonalization;
    no repeated SVD is needed. This fallback stores an N by D residual feature
    matrix and costs O(N D) per subsequent update. Kernel-only inputs cannot
    recover information already lost when forming their Gram matrix.
    ``residuals`` exposes diagonal residuals in original kernel units.
    """

    def __init__(self, matrix: KernelMatrix, *, n_pool: int | None = None, block_size: int = 32):
        self.matrix = matrix
        self.n_total = matrix.get_number_of_columns()
        self.n_pool = _pool_size(self.n_total, n_pool)
        self.block_size = _integer(block_size, "block_size")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive.")
        diagonal = matrix.get_diag().detach()
        if (diagonal.shape != (self.n_total,) or diagonal.is_complex()
                or not torch.isfinite(diagonal).all() or (diagonal < 0).any()):
            raise ValueError("ProjectionResidual requires a finite, nonnegative kernel diagonal.")
        epsilon = torch.finfo(diagonal.dtype).eps if diagonal.is_floating_point() else torch.finfo(torch.float64).eps
        self._tolerance = 64 * epsilon
        self._feature_trigger = epsilon ** .5
        diagonal = diagonal.to(dtype=torch.float64)
        self._scale = diagonal.max() if self.n_total else diagonal.new_tensor(1.0)
        if self._scale == 0:
            self._scale = diagonal.new_tensor(1.0)
        self._diagonal = diagonal / self._scale
        if ((diagonal > 0) & (self._diagonal == 0)).any():
            raise ValueError("Kernel dynamic range exceeds float64 normalization precision.")
        self._residuals = self._diagonal.clone()
        self._denominator = self._diagonal[:self.n_pool].sum()
        self._rows = diagonal.new_empty((0, self.n_total))
        self._rank = 0
        self._feature_residual = None
        self._basis = None
        self.selected_indices: list[int] = []
        self._used: set[int] = set()

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def residuals(self) -> torch.Tensor:
        return self._residuals * self._scale

    @property
    def error(self) -> float:
        if self._denominator == 0:
            return 0.0
        return float(self._residuals[:self.n_pool].sum() / self._denominator)

    @property
    def max_relative_residual(self) -> float:
        positive = self._diagonal[:self.n_pool] > 0
        if not positive.any():
            return 0.0
        return float((self._residuals[:self.n_pool][positive] / self._diagonal[:self.n_pool][positive]).max())

    @property
    def storage_bytes(self) -> int:
        """Allocated factor and diagonal-vector storage; excludes the kernel."""
        count = self._rows.numel() + self._diagonal.numel() + self._residuals.numel() + 2
        if self._feature_residual is not None:
            count += self._feature_residual.numel() + self._basis.numel()
        return count * 8

    @property
    def backend(self) -> str:
        return "feature_qr" if self._feature_residual is not None else "kernel_cholesky"

    def _start_feature_backend(self, index: int, raw_column: torch.Tensor) -> bool:
        """Recover the selected span from explicit features, if available."""
        if isinstance(self.matrix, FeatureKernelMatrix):
            stored = self.matrix.mat.detach().to(device=self._diagonal.device, dtype=torch.float64)
            features = stored.permute(1, 0, 2).reshape(self.n_total, -1) / stored.shape[0] ** .5
        else:
            features = getattr(self.matrix, "features", None)
        if features is None:
            return False
        if (features.ndim != 2 or len(features) != self.n_total
                or not features.is_floating_point() or not torch.isfinite(features).all()):
            raise ValueError("Linear kernel features must be a finite N by D floating-point tensor.")
        features = features.detach().to(device=self._diagonal.device, dtype=torch.float64) / self._scale.sqrt()
        diagonal = features.square().sum(1)
        expected_column = features @ features[index]
        column_slack = self._tolerance * torch.sqrt(diagonal * diagonal[index])
        if (not torch.allclose(diagonal, self._diagonal, rtol=self._tolerance, atol=0)
                or ((raw_column - expected_column).abs() > column_slack).any()):
            raise ValueError("Explicit features do not describe the supplied linear kernel.")
        selected = self.selected_indices + [index]
        rows = features[selected]
        if rows.shape[1]:
            _, singular_values, right = torch.linalg.svd(rows, full_matrices=False)
            cutoff = max(rows.shape) * torch.finfo(torch.float64).eps * singular_values[0]
            basis = right[singular_values > cutoff]
        else:
            basis = rows.new_empty((0, 0))
        self._diagonal = diagonal
        self._denominator = diagonal[:self.n_pool].sum()
        self._feature_residual = features
        for start in range(0, self.n_total, 4096):
            chunk = self._feature_residual[start:start + 4096]
            chunk -= (chunk @ basis.T) @ basis
        self._feature_residual[selected] = 0
        self._residuals = self._feature_residual.square().sum(1)
        self._basis = basis
        self._rank = len(basis)
        self._rows = self._rows.new_empty((0, self.n_total))
        return True

    def _update_feature_backend(self, index: int) -> None:
        """One reorthogonalized feature-space projection, without a new SVD."""
        vector = self._feature_residual[index].clone()
        for _ in range(2):
            vector -= (self._basis @ vector) @ self._basis
        norm = torch.linalg.vector_norm(vector)
        cutoff = (max(self._feature_residual.shape[1], len(self.selected_indices) + 1)
                  * torch.finfo(torch.float64).eps * self._diagonal[index].sqrt())
        if norm <= cutoff:
            return
        vector /= norm
        self._basis = torch.cat((self._basis, vector[None]))
        self._rank += 1
        for start in range(0, self.n_total, 4096):
            chunk = self._feature_residual[start:start + 4096]
            chunk -= (chunk @ vector)[:, None] * vector
        self._feature_residual[index] = 0
        self._residuals = self._feature_residual.square().sum(1)

    def update(self, index: int, kernel_column: torch.Tensor | None = None) -> dict:
        index = _indices([index], self.n_total)[0]
        previous_error = self.error
        if index not in self._used:
            if kernel_column is None:
                kernel_column = self.matrix.get_column(index)
            column = kernel_column.detach()
            if column.shape != (self.n_total,) or column.is_complex() or not torch.isfinite(column).all():
                raise ValueError("ProjectionResidual requires finite kernel columns matching its diagonal.")
            column = column.to(device=self._diagonal.device, dtype=torch.float64) / self._scale
            tolerance = self._tolerance * max(1, self._rank)
            if not torch.isclose(column[index], self._diagonal[index], rtol=tolerance, atol=0):
                raise ValueError("Kernel column diagonal does not match get_diag().")
            if self._feature_residual is not None:
                self._update_feature_backend(index)
            else:
                self._update_kernel_backend(index, column, tolerance)
            self._used.add(index)
            self.selected_indices.append(index)
        error = self.error
        return {"error": error, "gain": previous_error - error, "rank": self.rank,
                "max_relative_residual": self.max_relative_residual}

    def _update_kernel_backend(self, index: int, column: torch.Tensor, tolerance: float) -> None:
        raw_column = column
        if self._rank:
            column = column - self._rows[:self._rank, index] @ self._rows[:self._rank]
        pivot = self._residuals[index]
        # A truly zero residual column needs no feature-space allocation. A
        # small diagonal with nonzero off-diagonals can instead hide a useful
        # direction through Gram cancellation, including float32 zero pivots.
        zero_slack = (64 * torch.finfo(torch.float64).eps * max(1, self._rank)
                      * torch.sqrt(self._diagonal * self._diagonal[index]))
        if (self._rank and pivot <= self._feature_trigger * self._diagonal[index]
                and (column.abs() > zero_slack).any()
                and self._start_feature_backend(index, raw_column)):
            return
        if pivot > tolerance * self._diagonal[index]:
            row = column / torch.sqrt(pivot)
            residuals = self._residuals - row.square()
            if not torch.isfinite(residuals).all() or (residuals < -tolerance * self._diagonal).any():
                if self._start_feature_backend(index, raw_column):
                    return
                raise ValueError("Kernel is not PSD at this precision: negative projection residual.")
            if self._rank == len(self._rows):
                capacity = min(self.n_total, self._rank + self.block_size)
                rows = self._rows.new_empty((capacity, self.n_total))
                rows[:self._rank] = self._rows[:self._rank]
                self._rows = rows
            self._rows[self._rank] = row
            self._rank += 1
            self._residuals = residuals.clamp_min(0)
            self._residuals[index] = 0
        else:
            # A dependent selected point need not exhaust the pool rank.
            # PSD bounds every residual off-diagonal by sqrt(r_i r_p).
            bounds = torch.sqrt(self._residuals * pivot.clamp_min(0))
            slack = tolerance * torch.sqrt(self._diagonal * self._diagonal[index])
            if (column.abs() > bounds + slack).any():
                if self._start_feature_backend(index, raw_column):
                    return
                raise ValueError("Kernel is not PSD at this precision: inconsistent zero pivot.")


def evaluate_subset(matrix: KernelMatrix, indices: Iterable[int], *, n_pool: int | None = None,
                    initial_indices: Iterable[int] = ()) -> dict:
    """Evaluate a complete subset or ordered prefixes with any PSD kernel.

    Initial indices condition the projection and are excluded from the
    selected count. History starts *after* conditioning, followed by one error
    per distinct newly selected index. The helper makes no stopping decision.
    """
    evaluator = ProjectionResidual(matrix, n_pool=n_pool)
    initial = _indices(initial_indices, evaluator.n_total)
    initial_set = set(initial)
    selected = [i for i in _indices(indices, evaluator.n_total) if i not in initial_set]
    for index in initial:
        evaluator.update(index)
    history = [evaluator.error]
    for index in selected:
        history.append(evaluator.update(index)["error"])
    return {"error": evaluator.error, "represented_fraction": 1 - evaluator.error,
            "max_relative_residual": evaluator.max_relative_residual, "rank": evaluator.rank,
            "selected_count": len(selected), "residual_history": history}


def evaluate_feature_subset(features: torch.Tensor, indices: Iterable[int], *,
                            initial_indices: Iterable[int] = (), n_pool: int | None = None,
                            row_chunk_size: int = 4096) -> dict:
    """Evaluate an arbitrary whole subset using row-space SVD and block GEMM.

    This is the same linear-kernel objective as ``ProjectionResidual`` without
    assigning an ordering or incremental stopping semantics to a batch method
    such as DIRECT. No full kernel or N by m reconstruction coefficients are
    formed. ``residual_history`` is None because only the complete set matters.
    """
    if (features.ndim != 2 or features.is_complex() or not features.is_floating_point()
            or not torch.isfinite(features).all()):
        raise ValueError("features must be a finite real floating-point N by D tensor.")
    n_total = len(features)
    n_pool = _pool_size(n_total, n_pool)
    row_chunk_size = _integer(row_chunk_size, "row_chunk_size")
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive.")
    initial = _indices(initial_indices, n_total)
    initial_set = set(initial)
    selected = [i for i in _indices(indices, n_total) if i not in initial_set]
    subset = initial + selected
    features = features.detach()
    scale = features.abs().max().double() if features.numel() else features.new_tensor(1.0, dtype=torch.float64)
    if scale == 0:
        scale = scale.new_tensor(1.0)
    basis = features.new_empty((0, features.shape[1]), dtype=torch.float64)
    if subset and features.shape[1]:
        rows = features[subset].double() / scale
        _, singular_values, right = torch.linalg.svd(rows, full_matrices=False)
        # SVD operates on the explicit features in float64, rather than on an
        # already rounded Gram matrix. Its numerical-rank tolerance reflects
        # that computation, not the representation's original storage dtype.
        cutoff = max(rows.shape) * torch.finfo(torch.float64).eps * singular_values[0]
        basis = right[singular_values > cutoff]
    numerator = scale.new_tensor(0.0)
    denominator = scale.new_tensor(0.0)
    maximum = scale.new_tensor(0.0)
    for start in range(0, n_pool, row_chunk_size):
        rows = features[start:min(start + row_chunk_size, n_pool)].double() / scale
        diagonal = rows.square().sum(dim=1)
        # Explicit residual vectors avoid cancellation in diag - ||projection||².
        residuals = (rows - (rows @ basis.T) @ basis).square().sum(dim=1)
        residuals = torch.minimum(residuals, diagonal)
        numerator += residuals.sum()
        denominator += diagonal.sum()
        positive = diagonal > 0
        if positive.any():
            maximum = torch.maximum(maximum, (residuals[positive] / diagonal[positive]).max())
    error = float(numerator / denominator) if denominator > 0 else 0.0
    return {"error": error, "represented_fraction": 1 - error,
            "max_relative_residual": float(maximum), "rank": len(basis),
            "selected_count": len(selected), "residual_history": None}
