"""Optional FP32 PaiNN edge kernels. Graph sizes are runtime arguments."""

import triton
import triton.language as tl


@triton.jit
def _message_forward(S, V, W, U, IX, OUT, N, E,
                     F: tl.constexpr, BF: tl.constexpr, BE: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * BE + tl.arange(0, BE)
    feature = tl.arange(0, BF)
    lanes = (edge[:, None] < E) & (feature[None, :] < F)
    center = tl.load(IX + edge * 2, edge < E, other=0).to(tl.int64)
    neighbor = tl.load(IX + edge * 2 + 1, edge < E, other=0).to(tl.int64)
    # A malformed graph must never index beyond the allocated node arrays.
    in_range = (center >= 0) & (center < N) & (neighbor >= 0) & (neighbor < N)
    valid = lanes & in_range[:, None]
    node = neighbor[:, None] * (3 * F) + feature[None, :]
    wp = edge[:, None] * (3 * F) + feature[None, :]
    a = tl.load(S + node, valid, other=0) * tl.load(W + wp, valid, other=0)
    b = tl.load(S + node + F, valid, other=0) * tl.load(W + wp + F, valid, other=0)
    c = tl.load(S + node + 2 * F, valid, other=0) * tl.load(W + wp + 2 * F, valid, other=0)
    out = center[:, None] * (4 * F) + feature[None, :]
    tl.atomic_add(OUT + out, c, valid, sem="relaxed")
    for k in tl.static_range(3):
        vector = tl.load(V + node + k * F, valid, other=0)
        unit = tl.load(U + edge * 3 + k, edge < E, other=0)
        tl.atomic_add(OUT + out + (k + 1) * F,
                      vector * a + unit[:, None] * b, valid, sem="relaxed")


@triton.jit
def _message_backward(S, V, W, U, IX, G, GS, GV, GW, GU,
                      N, E, F: tl.constexpr,
                      BF: tl.constexpr, BE: tl.constexpr,
                      NEED_S: tl.constexpr, NEED_V: tl.constexpr,
                      NEED_W: tl.constexpr, NEED_U: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * BE + tl.arange(0, BE)
    feature = tl.arange(0, BF)
    lanes = (edge[:, None] < E) & (feature[None, :] < F)
    center = tl.load(IX + edge * 2, edge < E, other=0).to(tl.int64)
    neighbor = tl.load(IX + edge * 2 + 1, edge < E, other=0).to(tl.int64)
    # A malformed graph must never index beyond the allocated node arrays.
    in_range = (center >= 0) & (center < N) & (neighbor >= 0) & (neighbor < N)
    valid = lanes & in_range[:, None]
    node = neighbor[:, None] * (3 * F) + feature[None, :]
    wp = edge[:, None] * (3 * F) + feature[None, :]
    gp = center[:, None] * (4 * F) + feature[None, :]
    s0 = tl.load(S + node, valid, other=0)
    s1 = tl.load(S + node + F, valid, other=0)
    s2 = tl.load(S + node + 2 * F, valid, other=0)
    w0 = tl.load(W + wp, valid, other=0)
    w1 = tl.load(W + wp + F, valid, other=0)
    w2 = tl.load(W + wp + 2 * F, valid, other=0)
    gc = tl.load(G + gp, valid, other=0)
    av = tl.full((BE, BF), 0., tl.float32)
    au = tl.full((BE, BF), 0., tl.float32)
    for k in tl.static_range(3):
        g = tl.load(G + gp + (k + 1) * F, valid, other=0)
        v = tl.load(V + node + k * F, valid, other=0)
        u = tl.load(U + edge * 3 + k, edge < E, other=0)
        av += g * v
        au += g * u[:, None]
        if NEED_V:
            tl.atomic_add(GV + node + k * F, g * (w0 * s0), valid, sem="relaxed")
        if NEED_U:
            gu = tl.sum(g * (w1 * s1), axis=1)
            tl.store(GU + edge * 3 + k, gu, edge < E)
    if NEED_S:
        tl.atomic_add(GS + node, av * w0, valid, sem="relaxed")
        tl.atomic_add(GS + node + F, au * w1, valid, sem="relaxed")
        tl.atomic_add(GS + node + 2 * F, gc * w2, valid, sem="relaxed")
    if NEED_W:
        tl.store(GW + wp, av * s0, lanes)
        tl.store(GW + wp + F, au * s1, lanes)
        tl.store(GW + wp + 2 * F, gc * s2, lanes)


def forward(scalar, vector, weight, unit, edges, output):
    features = scalar.shape[1] // 3
    _message_forward[(triton.cdiv(edges.shape[0], 4),)](
        scalar, vector, weight, unit, edges, output, scalar.shape[0], edges.shape[0],
        F=features, BF=triton.next_power_of_2(features), BE=4,
        num_warps=4, enable_fp_fusion=False,
    )


def backward(scalar, vector, weight, unit, edges, gradient, needed):
    gs = scalar.new_zeros(scalar.shape) if needed[0] else None
    gv = vector.new_zeros(vector.shape) if needed[1] else None
    gw = weight.new_empty(weight.shape) if needed[2] else None
    gu = unit.new_empty(unit.shape) if needed[3] else None
    features = scalar.shape[1] // 3
    _message_backward[(triton.cdiv(edges.shape[0], 4),)](
        scalar, vector, weight, unit, edges, gradient.contiguous(),
        gs if gs is not None else scalar, gv if gv is not None else vector,
        gw if gw is not None else weight, gu if gu is not None else unit,
        scalar.shape[0], edges.shape[0],
        F=features, BF=triton.next_power_of_2(features), BE=4,
        NEED_S=needed[0], NEED_V=needed[1], NEED_W=needed[2], NEED_U=needed[3],
        num_warps=4, enable_fp_fusion=False,
    )
    return gs, gv, gw, gu, None
