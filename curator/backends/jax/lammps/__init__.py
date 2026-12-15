"""Load Curator's non-pickle JAX potentials in ML-IAP Unified."""


def load_unified(path):
    """Read a deployed NPZ. The first callback selects host or Kokkos CUDA."""
    from .unified import JAXUnified

    return JAXUnified(path)
