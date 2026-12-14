"""Budget-independent selection sequences with reusable, unregularized columns.

Every iterator yields ``(pool_index, kernel_column)``. Scientific stopping
criteria belong to the caller, not these selection rules. Randomized methods
own a seeded generator; reproducing a prefix requires the same inputs, seed,
algorithm parameters, and numerical environment. No full Gram matrix is built.
"""
from __future__ import annotations

import copy
import math
import operator
from collections.abc import Iterator

import torch

from .kernel import FeatureKernelMatrix, KernelMatrix


SelectionStream = Iterator[tuple[int, torch.Tensor]]


def _pool_diagonal(matrix: KernelMatrix, n_train: int) -> tuple[int, torch.Tensor]:
    try:
        n_train = operator.index(n_train)
    except TypeError as exc:
        raise ValueError("n_train must be an integer.") from exc
    n_total = matrix.get_number_of_columns()
    if not 0 <= n_train <= n_total:
        raise ValueError("n_train must lie between zero and the number of columns.")
    diag = matrix.get_diag().detach()
    if diag.shape != (n_total,) or not diag.is_floating_point():
        raise ValueError("The kernel diagonal must be a floating-point vector.")
    if not torch.isfinite(diag).all() or (diag < 0).any():
        raise ValueError("A finite, nonnegative kernel diagonal is required.")
    return n_total - n_train, diag


def _column(matrix: KernelMatrix, index: int, diag: torch.Tensor) -> torch.Tensor:
    column = matrix.get_column(index).detach()
    if column.shape != diag.shape or column.device != diag.device or not torch.isfinite(column).all():
        raise ValueError("Expected finite kernel columns matching the diagonal and device.")
    return column


def _distances(matrix: KernelMatrix, index: int, diag: torch.Tensor, column: torch.Tensor) -> torch.Tensor:
    if type(matrix).get_sq_dists is KernelMatrix.get_sq_dists:
        return diag[index] + diag - 2 * column
    # Preserve custom clamping/validation without recomputing an expensive
    # column or temporarily mutating the caller's kernel object.
    view = copy.copy(matrix)
    view.get_column = lambda i: column if int(i) == index else matrix.get_column(i)
    return view.get_sq_dists(index)


def _append_rows(storage: torch.Tensor, count: int, values: torch.Tensor, limit: int) -> torch.Tensor:
    """Geometrically grow a factor, rather than reserving a pool-sized square."""
    needed = count + len(values)
    if needed > len(storage):
        capacity = min(limit, max(needed, 16, 2 * len(storage)))
        grown = storage.new_empty((capacity, storage.shape[1]))
        grown[:count] = storage[:count]
        storage = grown
    storage[count:needed] = values
    return storage


def iter_lcmd(
    matrix: KernelMatrix, n_train: int = 0, *, scores: list[float] | None = None,
) -> SelectionStream:
    """LCMD's original distance-weighted largest-cluster sequence.

    The last ``n_train`` rows condition the selection and are never yielded.
    First-pivot and tie behavior match ``lcmd_greedy``. Each selected or training
    point needs just one kernel-column computation, including custom distance
    validation. A dependent point is still yielded: the evaluator decides
    whether it contributes any new linear direction.
    """
    n_pool, diag = _pool_diagonal(matrix, n_train)
    if not n_pool:
        return
    selected = torch.zeros(n_pool, dtype=torch.bool, device=diag.device)
    closest = torch.zeros(n_pool, dtype=torch.long, device=diag.device)
    first = n_pool if n_train else int(diag.argmax())
    column = _column(matrix, first, diag)
    distances = _distances(matrix, first, diag, column)[:n_pool].clone()
    if not n_train:
        selected[first] = True
        distances[first] = 0
        if scores is not None:
            scores.append(float(diag[first]))
        yield first, column
    for step in range(1, len(diag)):
        if step < n_train:
            index = n_pool + step
        else:
            weights = torch.bincount(closest, weights=distances, minlength=step)
            priorities = torch.where(
                weights[closest] == weights.max(), distances,
                torch.full_like(distances, -float("inf")),
            ).masked_fill(selected, -float("inf"))
            index = int(priorities.argmax())
            if scores is not None:
                scores.append(float(distances[index]))
            selected[index] = True
        column = _column(matrix, index, diag)
        new_distances = _distances(matrix, index, diag, column)[:n_pool]
        closer = new_distances < distances
        closest = torch.where(closer, step, closest)
        distances = torch.where(closer, new_distances, distances)
        distances[selected] = 0
        if step >= n_train:
            yield index, column


def iter_maxdist(
    matrix: KernelMatrix, n_train: int = 0, *, scores: list[float] | None = None,
) -> SelectionStream:
    """Farthest-point sequence, preserving the legacy fixed-budget objective."""
    n_pool, diag = _pool_diagonal(matrix, n_train)
    if not n_pool:
        return
    distances = diag.new_full((n_pool,), float("inf"))
    selected = torch.zeros(n_pool, dtype=torch.bool, device=diag.device)
    for index in range(n_pool, len(diag)):
        column = _column(matrix, index, diag)
        distances = torch.minimum(distances, _distances(matrix, index, diag, column)[:n_pool])
    index = int(distances.argmax()) if n_train else int(diag.argmax())
    for step in range(n_pool):
        if scores is not None:
            scores.append(float(distances[index] if step or n_train else diag[index]))
        selected[index] = True
        column = _column(matrix, index, diag)
        distances = torch.minimum(distances, _distances(matrix, index, diag, column)[:n_pool])
        distances.masked_fill_(selected, -float("inf"))
        yield index, column
        index = int(distances.argmax())


def _iter_cholesky(
    matrix: KernelMatrix, n_train: int, regularization: float, seed: int | None,
    *, absolute_ridge: float | None = None, scores: list[float] | None = None,
) -> SelectionStream:
    n_pool, original_diag = _pool_diagonal(matrix, n_train)
    regularization = _check_ridge(regularization, absolute_ridge)
    if not n_pool:
        return
    diag = original_diag.to(torch.float64)
    maximum = diag[:n_pool].max()
    scale = maximum * (diag[:n_pool] / maximum).mean() if maximum > 0 else diag.new_tensor(1.0)
    if absolute_ridge is not None and regularization > 0:
        regularization = float(scale.new_tensor(regularization) / scale)
        if not math.isfinite(regularization) or regularization <= 0:
            raise ValueError("absolute_ridge cannot be represented at this kernel scale.")
    scaled_diag = diag / scale
    residual = scaled_diag + regularization
    if not torch.isfinite(residual).all():
        raise ValueError("Kernel scaling overflowed; rescale the kernel.")
    epsilon = 64 * torch.finfo(torch.float64).eps
    tolerance = epsilon * max(1.0, float(residual.max()))
    factor = diag.new_empty((0, len(diag)))
    used = torch.zeros(len(diag), dtype=torch.bool, device=diag.device)
    generator = None if seed is None else torch.Generator(device=diag.device).manual_seed(seed)
    rank = 0
    for step in range(len(diag)):
        minimum = epsilon * max(1, rank) * scaled_diag if regularization == 0 else torch.zeros_like(diag)
        if step < n_train:
            index = n_pool + step
        else:
            unavailable = used[:n_pool] | (residual[:n_pool] <= minimum[:n_pool])
            if unavailable.all():
                if regularization > 0:
                    raise ValueError("Regularized Cholesky encountered a nonpositive pivot.")
                return
            priorities = residual[:n_pool].masked_fill(unavailable, 0 if generator is not None else -float("inf"))
            if generator is None:
                index = int(priorities.argmax())
            else:
                index = int(torch.multinomial(priorities / priorities.max(), 1, generator=generator))
        pivot = residual[index]
        used[index] = True
        if pivot <= minimum[index]:
            if regularization == 0:
                continue  # A dependent training point adds no new direction.
            raise ValueError("Regularized Cholesky encountered a nonpositive pivot.")
        raw_column = _column(matrix, index, original_diag)
        column = raw_column.to(torch.float64) / scale
        column[index] += regularization
        if rank:
            column = column - factor[:rank, index] @ factor[:rank]
        row = column / pivot.sqrt()
        factor = _append_rows(factor, rank, row[None], len(diag))
        rank += 1
        residual = residual - row.square()
        slack = epsilon * rank * scaled_diag if regularization == 0 else torch.full_like(diag, tolerance * rank)
        if not torch.isfinite(residual).all() or (residual[~used] < -slack[~used]).any():
            raise ValueError("Cholesky encountered invalid conditional variances. The kernel is not PSD at this precision.")
        if step >= n_train:
            if scores is not None:
                adjustment = -math.log(regularization) if regularization else math.log(float(scale))
                scores.append(math.log(float(pivot)) + adjustment)
            yield index, raw_column


def _check_ridge(regularization: float, absolute_ridge: float | None) -> float:
    name = "regularization" if absolute_ridge is None else "absolute_ridge"
    try:
        value = float(regularization if absolute_ridge is None else absolute_ridge)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite nonnegative number.") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number.")
    return value


def iter_maxdet(
    matrix: KernelMatrix, n_train: int = 0, regularization: float = 1e-6,
    *, absolute_ridge: float | None = None, scores: list[float] | None = None,
) -> SelectionStream:
    """Greedy logdet sequence with the legacy pool-mean-scaled relative ridge.

    Yielded columns never include the selection ridge. With zero ridge the
    stream ends at numerical rank exhaustion; positive ridge can fill the pool.
    Set absolute_ridge in kernel units to override the relative regularization.
    Optional scores record the marginal log determinant gains of each pick.
    """
    yield from _iter_cholesky(
        matrix, n_train, regularization, None, absolute_ridge=absolute_ridge, scores=scores,
    )


def iter_rpcholesky(matrix: KernelMatrix, n_train: int = 0, seed: int = 0) -> SelectionStream:
    """Sample pivots proportional to remaining unregularized diagonal error."""
    yield from _iter_cholesky(matrix, n_train, 0.0, seed)


def iter_random(matrix: KernelMatrix, n_train: int = 0, seed: int = 0) -> SelectionStream:
    """Prefixes of one seeded permutation, independent of the requested budget."""
    n_pool, diag = _pool_diagonal(matrix, n_train)
    generator = torch.Generator().manual_seed(seed)
    for index in torch.randperm(n_pool, generator=generator).tolist():
        yield index, _column(matrix, index, diag)


def _rbrp_column(matrix, index, diag, features, norms, scale, tolerance, native_features):
    column = _column(matrix, index, diag)
    if not native_features:
        expected = features @ features[index]
        slack = tolerance * torch.sqrt(norms * norms[index])
        if (torch.abs(column.double() / scale - expected) > slack).any():
            raise ValueError("Explicit RBRP features do not match the kernel column; a matching linear kernel is required.")
    return column


def iter_rbrp(
    matrix: KernelMatrix,
    n_train: int = 0,
    seed: int = 0,
    block_size: int = 32,
    block_tol: float | None = None,
    features: torch.Tensor | None = None,
) -> SelectionStream:
    """RBRP Algorithm 4, with fixed-size blocks and budget-independent prefixes.

    Reference: https://arxiv.org/html/2309.16002v3 . Residual-norm sampling
    without replacement is followed by local pivoted QR and robust block
    filtering. ``block_tol`` controls that local filtering, NOT stopping on the
    whole candidate pool. Numerical rank exhaustion ends the iterator.

    A matching explicit linear feature matrix is required: ``features`` or
    ``matrix.features`` is [N,D], or ``matrix.mat`` is [models,N,D] with the
    mean-of-model-Grams convention. The small local CPQR uses SciPy on CPU;
    global projections use torch on the input device. The iterator computes
    native block residuals for sampling. An independent projection evaluator
    currently maintains its own factors, so those projections are duplicated.
    Custom kernel implementations are checked against feature inner products
    for every accessed column; the native FeatureKernelMatrix is known to use
    that objective and avoids the duplicate dot products.
    """
    from scipy.linalg import qr

    n_pool, diag = _pool_diagonal(matrix, n_train)
    try:
        block_size = operator.index(block_size)
    except TypeError as exc:
        raise ValueError("block_size must be a positive integer.") from exc
    if block_size < 1:
        raise ValueError("block_size must be a positive integer.")
    block_tol = 1.0 / block_size if block_tol is None else float(block_tol)
    if not math.isfinite(block_tol) or not 0 <= block_tol <= 1:
        raise ValueError("block_tol must lie in [0,1].")
    native_features = (
        features is None and getattr(matrix, "features", None) is None
        and type(matrix).get_column is FeatureKernelMatrix.get_column
        and type(matrix).get_diag is FeatureKernelMatrix.get_diag
    )
    if features is None:
        features = getattr(matrix, "features", None)
    if features is None and hasattr(matrix, "mat"):
        stored = matrix.mat
        features = stored.permute(1, 0, 2).reshape(len(diag), -1) / math.sqrt(stored.shape[0])
    if features is None or features.ndim != 2 or features.shape[0] != len(diag):
        raise ValueError("RBRP requires explicit [N,D] features for the same linear kernel.")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("RBRP requires finite floating-point features.")
    if not n_pool or features.shape[1] == 0:
        return
    x = features.detach().to(device=diag.device, dtype=torch.float64)
    norms = x.square().sum(1)
    if not torch.isfinite(norms).all() or not torch.allclose(norms, diag.double(), rtol=1e-5, atol=1e-12):
        raise ValueError("Explicit RBRP features do not match the kernel diagonal.")
    scale = norms.max()
    if scale == 0:
        return
    x = x / scale.sqrt()
    initial_norms = x.square().sum(1)
    residual = initial_norms.clone()
    used = torch.zeros(len(diag), dtype=torch.bool, device=diag.device)
    basis = x.new_empty((0, x.shape[1]))
    rank = 0
    rank_limit = min(x.shape)
    tolerance = 64 * torch.finfo(torch.float64).eps
    column_tolerance = 64 * max(torch.finfo(diag.dtype).eps, torch.finfo(features.dtype).eps)
    # Condition on existing training rows without assuming their independence.
    for index in range(n_pool, len(diag)):
        _rbrp_column(matrix, index, diag, x, initial_norms, scale, column_tolerance, native_features)
        vector = x[index].clone()
        if rank:
            for _ in range(2):
                vector -= (basis[:rank] @ vector) @ basis[:rank]
        norm = vector.square().sum()
        used[index] = True
        if norm <= tolerance * max(1, rank) * initial_norms[index]:
            continue
        vector /= norm.sqrt()
        basis = _append_rows(basis, rank, vector[None], rank_limit)
        rank += 1
        residual = (residual - (x @ vector).square()).clamp_min(0)
    residual[used] = 0
    generator = torch.Generator(device=diag.device).manual_seed(seed)
    while rank < rank_limit:
        weights = residual[:n_pool].clone()
        weights[weights <= tolerance * max(1, rank) * initial_norms[:n_pool]] = 0
        available = int(torch.count_nonzero(weights))
        if not available:
            return
        sampled = torch.multinomial(weights / weights.max(), min(block_size, available), replacement=False, generator=generator)
        block = x[sampled].T
        if rank:
            for _ in range(2):
                block = block - basis[:rank].T @ (basis[:rank] @ block)
        q, r, permutation = qr(block.cpu().numpy(), mode="economic", pivoting=True, check_finite=False)
        r = torch.from_numpy(r).to(x.device)
        tail = r.square().sum(1).flip(0).cumsum(0).flip(0)
        keep = int(torch.count_nonzero(tail >= block_tol * tail[0]))
        permutation = torch.as_tensor(permutation.copy(), device=x.device)
        pivot_norms = initial_norms[sampled[permutation[:len(r.diagonal())]]]
        significant = r.diagonal().square() > tolerance * max(1, rank) * pivot_norms
        # Keep a leading independent prefix; discarded block members can be
        # sampled again after the current block updates the global residual.
        failures = torch.nonzero(~significant).flatten()
        numerical_rank = int(failures[0]) if len(failures) else len(significant)
        keep = min(keep, numerical_rank, rank_limit - rank)
        if keep == 0:
            return
        indices = sampled[permutation[:keep]]
        new_basis = torch.from_numpy(q[:, :keep].copy()).to(x.device).T
        basis = _append_rows(basis, rank, new_basis, rank_limit)
        rank += keep
        residual = (residual - (x @ new_basis.T).square().sum(1)).clamp_min(0)
        used[indices] = True
        residual[used] = 0
        for index in indices.tolist():
            yield index, _rbrp_column(matrix, index, diag, x, initial_norms, scale, column_tolerance, native_features)
