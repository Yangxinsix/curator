"""DPA4C radial functions, real harmonics and bispectrum coefficient tables."""

from functools import lru_cache

import e3nn_jax as e3
import jax.numpy as jnp
import numpy as np

from curator.core.dpa4c_basis import degree_triples, probe_entries


@lru_cache(maxsize=9)
def coupling(degrees):
    """Unit-norm Gaunt coefficients with DPA4C's order and sign convention."""
    cg = e3.clebsch_gordan(*degrees)
    # Only the vector block is Cartesian in the unpermuted frame.
    for axis, degree in enumerate(degrees):
        if degree == 1:
            cg = np.take(cg, [2, 0, 1], axis=axis)
    return cg * np.sign(cg[np.abs(cg) > 1.e-13][0])


def bispectrum_tables(l_max, ranks):
    """Keep checkpoint order, including empty entries for unused triples."""
    tables = {}
    for degrees in degree_triples(4):
        name = "".join(map(str, degrees))
        probes, scales = [], []
        flat = np.empty(0, dtype=np.int32)
        coefficients = np.empty(0)
        if degrees[-1] <= l_max:
            probes, scales = probe_entries(degrees, ranks)
            shape = tuple(ranks[d - 1] for d in degrees)
            flat = np.ravel_multi_index(np.asarray(probes).T, shape).astype(np.int32)
            if name not in ("112", "222"):
                coefficients = coupling(degrees)
        tables["bispectrum_probe_" + name] = np.asarray(probes, np.int32).reshape(-1, 3)
        tables["bispectrum_index_" + name] = flat
        tables["bispectrum_scale_" + name] = np.asarray(scales)
        tables["coupling_" + name] = coefficients
    return tables


def radial(params, distance, kind):
    r = distance[:, None]
    if kind == "gaussian":
        offsets = params["embeddings.radial.offsets"]
        widths = params["embeddings.radial.widths"]
        return jnp.exp((-0.5 / widths**2) * (r - offsets)**2)
    weights = params["embeddings.radial.bessel_weights"]
    argument = r * weights
    small = jnp.abs(argument) < 1.e-3
    safe = jnp.where(small, 1., argument)
    squared = argument**2
    series = 1. - squared / 6. + squared**2 / 120. - squared**3 / 5040.
    return jnp.where(small, weights * series, weights * jnp.sin(safe) / safe)


def cutoff_envelope(distance, active, cutoff):
    radius = jnp.minimum(distance, cutoff)
    x = radius / cutoff
    tail = (cutoff - radius) / cutoff
    envelope = tail**4 * (1. + x * (4. + x * (10. + x * (20. + 35. * x))))
    return jnp.where(active, envelope, 0.)


def higher_harmonics(direction, l_max):
    """Degree one stays Cartesian. Higher degrees use cyclically permuted axes."""
    return e3.spherical_harmonics(
        e3.Irreps.spherical_harmonics(l_max)[2:], direction[:, [1, 2, 0]],
        normalize=False, normalization="norm", algorithm=("recursive", "dense"),
    ).array
