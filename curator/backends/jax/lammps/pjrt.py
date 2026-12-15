"""Export a self-contained StableHLO kernel for the LAMMPS PJRT pair style."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory


def validate_capacity(max_atoms, max_edges):
    """Both packed buffers use signed 32-bit indexing in the pair style."""
    if any(type(n) is not int or n < 1 for n in (max_atoms, max_edges)):
        raise ValueError("--max-atoms and --max-edges must both be positive integers.")
    if max(2 + max_atoms + 2 * max_edges, max_atoms + 3 * max_edges) > 2**31 - 1:
        raise ValueError("--max-atoms and --max-edges overflow the int32 PJRT buffer lengths.")
    # LAMMPS reserves three bits in each neighbor index for flags.
    if max_atoms > 0x1FFFFFFF:
        raise ValueError("--max-atoms exceeds the LAMMPS NEIGHMASK limit of 536870911 atoms.")


def _portable_module(program, max_atoms, max_edges, dtype):
    """Check the actual PJRT entry point and remove exporter paths and stack traces."""
    from jaxlib.mlir import ir, passmanager
    from jaxlib.mlir.dialects import stablehlo

    with ir.Context() as context, ir.Location.unknown():
        stablehlo.register_dialect(context)
        module = stablehlo.deserialize_portable_artifact(context, program.mlir_module_serialized)
        signature = ir.SymbolTable(module.operation)["main"].type
        tensor = ir.RankedTensorType.get
        i32 = ir.IntegerType.get_signless(32)
        real = ir.F64Type.get() if dtype == "float64" else ir.F32Type.get()
        expected = ir.FunctionType.get(
            [tensor([2 + max_atoms + 2 * max_edges], i32), tensor([max_edges, 3], real)],
            [tensor([max_atoms + 3 * max_edges], real)],
        )
        if signature != expected:
            raise ValueError(f"Unexpected StableHLO entry point for LAMMPS PJRT: {signature}")
        passmanager.PassManager.parse("builtin.module(strip-debuginfo)").run(module.operation)
        # Preserve JAX export's compatibility window when reserializing.
        target = stablehlo.get_version_from_compatibility_requirement(
            stablehlo.StablehloCompatibilityRequirement.WEEK_4
        )
        return stablehlo.serialize_portable_artifact(module, target)


def export_stablehlo(source, path, *, max_atoms, max_edges, species=None, platform="cuda") -> dict:
    """Freeze effective EMA weights and calibration into a single-device PJRT program.

    The two contiguous inputs are int32 [n, m, z[N], (i,j)[M]] and real
    Cartesian displacements [M, 3]. The contiguous result packs atomic energies
    [N] followed by dE/ddr [M, 3]. N and M are static capacities, n and m
    are the live counts. The export host only needs a CPU, even for CUDA.
    """
    validate_capacity(max_atoms, max_edges)
    if platform not in ("cpu", "cuda"):
        raise ValueError("PJRT export platform must be 'cpu' or 'cuda'.")
    path = Path(path).expanduser()
    if path.suffix != ".mlirbc":
        raise ValueError("Use a separate .mlirbc path for the StableHLO program.")

    import jax
    from jax import export
    import jax.numpy as jnp

    from ..models import enable_x64, load_model
    from .kernel import make_kernel
    from .payload import export_payload

    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=path.parent) as directory,
        jax.default_device(jax.devices("cpu")[0]),
        jax.default_matmul_precision("highest"),
    ):
        weights = Path(directory) / "weights.npz"
        metadata = export_payload(source, weights, species=species)
        dtype = metadata["dtype"]
        with enable_x64(dtype == "float64"):
            model, params, calibration, _ = load_model(weights)
            kernel = make_kernel(model, calibration)

            def evaluate(packed, dr):
                z = packed[2:2 + max_atoms]
                edges = packed[2 + max_atoms:].reshape(max_edges, 2)
                atomic, gradient = kernel(params, z, edges, dr, packed[0], packed[1])
                return jnp.concatenate((atomic, gradient.reshape(-1)))

            # Geometry-independent models still have the same two-buffer ABI.
            program = export.export(jax.jit(evaluate, keep_unused=True), platforms=(platform,))(
                jax.ShapeDtypeStruct((2 + max_atoms + 2 * max_edges,), jnp.int32),
                jax.ShapeDtypeStruct((max_edges, 3), dtype),
            )
            data = _portable_module(program, max_atoms, max_edges, dtype)
        tmp = Path(directory) / path.name
        tmp.write_bytes(data)
        tmp.replace(path)
    return dict(metadata, max_atoms=max_atoms, max_edges=max_edges, platform=platform,
                sha256=hashlib.sha256(data).hexdigest())
