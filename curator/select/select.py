import inspect
import math
import operator
from bisect import bisect_right
from itertools import islice
from typing import Any, Callable, Optional

import torch
from .kernel import KernelMatrix
from .streams import _check_ridge, iter_lcmd, iter_maxdet, iter_maxdist


def _call_selection(
    selection_fn: Callable[..., torch.Tensor],
    *,
    selection_kwargs: Optional[dict[str, Any]] = None,
    **base_kwargs: Any,
) -> torch.Tensor:
    """Call a selection function with shared framework kwargs plus user options."""
    signature = inspect.signature(selection_fn)
    params = signature.parameters
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
    user_kwargs = dict(selection_kwargs or {})
    if not accepts_kwargs:
        unknown = sorted(key for key in user_kwargs if key not in params)
        if unknown:
            name = getattr(selection_fn, "__name__", str(selection_fn))
            raise TypeError(f"{name} got unsupported selection_kwargs: {unknown}")

    call_kwargs = {
        key: value
        for key, value in base_kwargs.items()
        if accepts_kwargs or key in params
    }
    call_kwargs.update(user_kwargs)
    return selection_fn(**call_kwargs)


def max_diag(matrix: KernelMatrix, batch_size: int, n_train: int = 0) -> torch.Tensor:
    """Select the largest pool diagonals, excluding any training tail."""
    n_pool, budget = _selection_sizes(matrix, batch_size, n_train)
    scores = matrix.get_diag()[:n_pool]
    return torch.argsort(scores)[n_pool - budget:]


def _selection_sizes(matrix: KernelMatrix, batch_size: int, n_train: int) -> tuple[int, int]:
    """Validate the shared pool/train layout and cap the requested pool budget."""
    try:
        batch_size = operator.index(batch_size)
        n_train = operator.index(n_train)
    except TypeError as exc:
        raise ValueError("batch_size and n_train must be integers.") from exc
    n_total = matrix.get_number_of_columns()
    if batch_size < 0:
        raise ValueError("batch_size must be nonnegative.")
    if not 0 <= n_train <= n_total:
        raise ValueError("n_train must be between zero and the number of kernel columns.")
    n_pool = n_total - n_train
    return n_pool, min(batch_size, n_pool)


def _prefix(matrix, stream, budget: int) -> torch.Tensor:
    indices = [i for i, _ in islice(stream, budget)]
    return torch.tensor(indices, device=matrix.get_diag().device, dtype=torch.long)


def max_dist_greedy(
    matrix: KernelMatrix, batch_size: int, n_train: int = 0, *, scores: Optional[list[float]] = None,
) -> torch.Tensor:
    """Farthest-point selection with the last n_train columns as initial centres."""
    _, budget = _selection_sizes(matrix, batch_size, n_train)
    return _prefix(matrix, iter_maxdist(matrix, n_train, scores=scores), budget)


def max_det_greedy(
    matrix: KernelMatrix,
    batch_size: int,
    n_train: int = 0,
    regularization: float = 1e-6,
    *,
    absolute_ridge: Optional[float] = None,
    scores: Optional[list[float]] = None,
) -> torch.Tensor:
    """Greedily maximise a regularised kernel determinant at a fixed budget.

    The objective is ``logdet(K[S,S] + lambda * I)``, equivalently
    ``logdet(I + K[S,S] / lambda)`` at a fixed cardinality, where
    ``lambda = regularization * mean(diag(K)[:n_pool])``. A zero pool diagonal
    uses scale 1. The default relative ridge is a numerical-stability rule,
    not a tuned or empirically optimal selection hyperparameter. Supplying
    ``absolute_ridge`` overrides ``regularization`` with lambda in kernel units.
    If supplied, ``scores`` receives the marginal gains in logdet(I + K / lambda)
    (logdet(K) for an unregularised objective).

    The final ``n_train`` columns, when present, are conditioned on first using
    the same regularised kernel. Only pool indices are returned. This maximises
    the joint log determinant minus the fixed training-set log determinant.

    Incremental Cholesky updates use float64 and fetch individual columns, not
    the full Gram matrix. ``regularization=0`` requests the unregularised
    objective; numerical rank exhaustion then raises instead of silently
    returning fewer structures. Kernel columns must describe a finite PSD
    matrix; float64 accumulation cannot repair inaccurate input kernel values.
    """
    _, batch_size = _selection_sizes(matrix, batch_size, n_train)
    if not batch_size:
        _check_ridge(regularization, absolute_ridge)
    stream = iter_maxdet(
        matrix, n_train, regularization, absolute_ridge=absolute_ridge, scores=scores,
    )
    selected = _prefix(matrix, stream, batch_size)
    if len(selected) != batch_size:
        raise ValueError(
            "Unregularized MaxDet exhausted the numerical kernel rank before "
            "the requested budget. Use positive regularization."
        )
    return selected


def max_det_greedy_local(
    matrix: KernelMatrix,
    batch_size: int,
    num_atoms: torch.Tensor,
    n_train: int = 0,
    regularization: float = 1e-6,
) -> torch.Tensor:
    """Choose structures in order of their first selected atomic pivot.

    Atomic columns are contiguous by structure. The training tail and n_train
    count atoms. The selection budget and output indices count structures.
    """
    n_pool, budget = _selection_sizes(matrix, batch_size, n_train)
    if num_atoms.ndim != 1 or num_atoms.is_floating_point() or (num_atoms <= 0).any():
        raise ValueError("num_atoms must contain positive integer counts.")
    ends = num_atoms.cumsum(0).tolist()
    if (ends[-1] if ends else 0) != matrix.num_columns or (n_pool and n_pool not in ends):
        raise ValueError("Atom counts and training boundary must match whole structures.")
    device = matrix.get_diag().device
    if budget == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    chosen = {}
    budget = min(budget, bisect_right(ends, n_pool))
    for atom, _ in iter_maxdet(matrix, n_train, regularization):
        chosen[bisect_right(ends, atom)] = None
        if len(chosen) == budget:
            break
    return torch.tensor(list(chosen), device=device, dtype=torch.long)


def lcmd_greedy(
    matrix: KernelMatrix, batch_size: int, n_train: int = 0, *, scores: Optional[list[float]] = None,
) -> torch.Tensor:
    """Distance-weighted largest-cluster selection with optional training centres."""
    _, budget = _selection_sizes(matrix, batch_size, n_train)
    return _prefix(matrix, iter_lcmd(matrix, n_train, scores=scores), budget)


def direct_birch(
    matrix: KernelMatrix,
    batch_size: int,
    n_train: int = 0,
    n_clusters: Optional[int] = None,
    k: int = 1,
    threshold: float = 0.5,
    weighting_pcs: bool = True,
    selection_criteria: str = "center",
    random_state: Optional[int] = None,
    max_threshold_adjustments: int = 20,
    *,
    stable_center_ties: bool = False,
) -> torch.Tensor:
    """DIRECT-style whole-subset selection. Use DirectSelector to reuse PCA.

    Set stable_center_ties to prefer earlier pool indices for equal distances
    to the cluster center, including exact two-point midpoints.
    """
    from .direct import DirectSelector

    if not hasattr(matrix, "mat"):
        raise ValueError("direct_birch requires a FeatureKernelMatrix with stored features.")
    n_pool, batch_size = _selection_sizes(matrix, batch_size, n_train)
    if batch_size == 0:
        return torch.empty(0, dtype=torch.long, device=matrix.mat.device)
    if k <= 0 or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("k and threshold must be positive and finite.")
    if selection_criteria not in {"center", "random"}:
        raise ValueError("selection_criteria must be 'center' or 'random'.")
    if batch_size == n_pool:
        return torch.arange(n_pool, dtype=torch.long, device=matrix.mat.device)

    return DirectSelector(
        matrix, n_train=n_train, n_clusters=n_clusters, k=k,
        threshold=threshold, weighting_pcs=weighting_pcs,
        selection_criteria=selection_criteria, random_state=random_state,
        max_threshold_adjustments=max_threshold_adjustments, stable_center_ties=stable_center_ties,
    ).select(batch_size)


def deterministic_CUR(
    matrix: KernelMatrix,
    batch_size: int,
    lambd: float = 0.1,
    eposilon: float = 1e-3,
    n_train: int = 0,
    max_iter: int = 1000,
) -> torch.Tensor:
    """Solve the normalized kernel CUR group-lasso objective by row updates."""
    n_pool, budget = _selection_sizes(matrix, batch_size, n_train)
    diag = matrix.get_diag()
    if not budget:
        return torch.empty(0, device=diag.device, dtype=torch.long)
    if not math.isfinite(lambd) or lambd < 0 or not math.isfinite(eposilon) or eposilon <= 0:
        raise ValueError("lambd must be finite and nonnegative and eposilon positive.")
    if not torch.isfinite(diag).all() or (diag < 0).any():
        raise ValueError("CUR requires a finite, nonnegative kernel diagonal.")
    n = matrix.num_columns
    weights = diag.new_zeros(n, n)
    identity = torch.eye(n, dtype=diag.dtype, device=diag.device)
    for _ in range(max_iter):
        previous = weights.clone()
        for i in range(n):
            if not diag[i]:
                continue
            z = matrix.get_column(i) @ (identity - weights) + diag[i] * weights[i]
            norm = torch.linalg.vector_norm(z)
            if norm > lambd:
                weights[i] = ((1 - lambd / norm) / diag[i]) * z
            else:
                weights[i].zero_()
        if torch.linalg.vector_norm(weights - previous) < eposilon:
            scores = torch.linalg.vector_norm(weights[:n_pool], dim=1)
            return torch.argsort(scores)[n_pool - budget:]
    raise RuntimeError("CUR failed to converge within max_iter.")
