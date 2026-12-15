"""The transpose of a halo gather sums ghost adjoints at their owners."""

import jax


TARGETS = ("curator_halo_forward", "curator_halo_reverse")


def make_exchange(call):
    """Bind a transport to one shape-preserving exchange of packed node rows."""
    @jax.custom_vjp
    def exchange(rows):
        return call(False, rows)

    def forward(rows):
        return call(False, rows), None

    def backward(_, adjoints):
        return (call(True, adjoints),)

    exchange.defvjp(forward, backward)
    return exchange


def _native_call(reverse, rows):
    try:
        from jax import ffi
    except ImportError:  # JAX 0.4.35
        from jax.extend import ffi

    # An empty partition still has to enter the same sequence of MPI swaps.
    out = jax.ShapeDtypeStruct(rows.shape, rows.dtype)
    return ffi.ffi_call(TARGETS[reverse], out, has_side_effect=True)(rows)


native_exchange = make_exchange(_native_call)
