"""Compare one JAX checkpoint in two real LAMMPS executables on one CUDA device.

Use a fresh output directory and a trusted PJRT plugin. Only the serial LAMMPS
children use the GPU. See interface/pjrt/README.md for a complete invocation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter

import numpy as np


def input_script(args, backend):
    """Include first-force latency in setup, keep dumps outside the MD loops."""
    kokkos = backend == "kokkos"
    script = f"""units metal
atom_style atomic
boundary p p p
atom_modify map array sort 10 2.0
newton on
read_data ../system.data
replicate {' '.join(map(str, args.replicate))}
"""
    if args.tilt:
        xy, xz, yz = args.tilt
        script += f"""change_box all triclinic
change_box all xy delta {xy} xz delta {xz} yz delta {yz} remap units box
"""
    script += f"""variable start timer
# The parent directory holds two deployments of the same JAX checkpoint.
pair_style {'curator' if kokkos else 'curator/pjrt'}
pair_coeff * * ../{backend}/model.json {' '.join(args.elements)}
neighbor {args.skin} bin
neigh_modify every 1 delay 0 check {'no' if args.rebuild else 'yes'}
thermo 0
thermo_style custom step temp pe etotal press
thermo_modify norm no format float %.16g
timestep {args.timestep}
fix motion all nve
run 0
variable ready timer
print "CURATOR_SETUP $(v_ready-v_start:%.9f)"
"""
    for name in ("initial", "final"):
        if name == "final":
            # Re-running setup resets neighbor displacement history and moves
            # list construction outside the timed region at every boundary.
            script += f"run {args.warmup}\n" + f"run {args.steps} pre no\n" * args.blocks
        script += f"""print "CURATOR_{name} $(pe:%.16g) $(press:%.16g)"
write_dump all custom {name}.dump id type xu yu zu fx fy fz modify format float %.16g sort id
"""
    if kokkos:
        # Report actual capacities, including ML-IAP's headroom. An extra
        # compilation would charge a second JIT to just one timed trajectory.
        script += '''python source here """
import gc, jax, jaxlib, os
from pathlib import Path
model, = [m for m in gc.get_objects() if type(m).__name__ == 'JAXUnified']
if model._device.platform not in ('gpu', 'cuda'):
    raise RuntimeError("Expected JAX on CUDA")
plugin = Path(os.environ["CURATOR_PJRT_PLUGIN"]).resolve()
mapped = Path("/proc/self/maps").read_text()
if str(plugin) not in mapped:
    raise RuntimeError("Kokkos must load the same CUDA plugin as CURATOR_PJRT_PLUGIN")
print("CURATOR_CAPACITY", *model.capacity, model._apply._cache_size(), flush=True)
print("CURATOR_GPU", jax.__version__, jaxlib.__version__, model._device.device_kind, flush=True)
del model
"""
'''
    return script


def _counts(log, label, blocks):
    # The first run is run 0. LAMMPS resets counters at warmup, then
    # reports cumulative counts across subsequent "pre no" blocks.
    counts = re.findall(rf"^{label} = (\d+)", log, re.M)
    changes = np.diff([int(n) for n in counts[1:]])
    if len(changes) != blocks or (changes < 0).any():
        raise ValueError(f"Invalid cumulative {label} counters")
    return changes.tolist()


def run(args, backend, trial):
    folder = args.output / f"{trial:02}-{backend}"
    folder.mkdir()
    (folder / "in.lammps").write_text(input_script(args, backend))
    env = dict(os.environ, JAX_DEFAULT_MATMUL_PRECISION="highest", JAX_ENABLE_COMPILATION_CACHE="false")
    env.setdefault("XLA_CLIENT_MEM_FRACTION", "0.10")
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    command = [str(getattr(args, backend).resolve())]
    if backend == "kokkos":
        env.pop("JAX_PLATFORM_NAME", None)
        env["JAX_PLATFORMS"] = "cuda"
        command += "-k on g 1 -sf kk -pk kokkos neigh half newton on".split()
    start = perf_counter()
    with (folder / "screen").open("w") as screen:
        proc = subprocess.run(command + ["-in", "in.lammps"], cwd=folder, env=env,
                              stdout=screen, stderr=subprocess.STDOUT)
    wall = perf_counter() - start
    text = (folder / "screen").read_text(errors="replace")
    if proc.returncode:
        raise RuntimeError(f"LAMMPS failed, see {folder}/screen\n{text[-1500:]}")
    log = (folder / "log.lammps").read_text()
    loops = re.findall(r"Loop time of (\S+) on 1 procs for (\d+) steps with (\d+) atoms", log)
    if ([int(line[1]) for line in loops] != [0, args.warmup] + [args.steps] * args.blocks
            or len({line[2] for line in loops}) != 1):
        raise ValueError(f"Unexpected LAMMPS run lengths in {folder}")
    seconds = [float(line[0]) for line in loops[2:]]
    setup = float(re.search(r"^CURATOR_SETUP (\S+)", log, re.M)[1])
    if not np.isfinite([setup, *seconds]).all() or min(seconds) <= 0 or setup < 0:
        raise ValueError("Invalid LAMMPS loop time")
    builds = _counts(log, "Neighbor list builds", args.blocks)
    if args.rebuild and any(n != args.steps for n in builds):
        raise ValueError("Expected one neighbor rebuild per step")
    result = dict(backend=backend, trial=trial, atoms=int(loops[-1][2]), wall_s=wall, setup_s=setup,
                  neighbor_builds=builds,
                  dangerous_builds=None if args.rebuild else _counts(log, "Dangerous builds", args.blocks),
                  loop_s=seconds, steps_per_s=args.steps / float(np.median(seconds)))
    if backend == "kokkos":
        if "kokkos_device" not in log or "Curator selected backend: jax" not in log:
            raise ValueError("Expected the Kokkos CUDA JAX adapter")
        version, lib, device = re.search(r"CURATOR_GPU (\S+) (\S+) (.+)", text).groups()
        result.update(jax=version, jaxlib=lib, device=device)
        match = re.search(r"CURATOR_CAPACITY (\d+) (\d+) (\d+)", text)
        if not match or int(match[3]) != 1:
            raise ValueError("Expected one compiled Kokkos shape. Check the output or use a shorter trajectory.")
        result["capacity"] = [int(match[1]), int(match[2])]
    else:
        match = re.search(r"Curator selected backend: pjrt .*max_atoms (\d+) max_edges (\d+) transfers (\w+)", log)
        if not match:
            raise ValueError("Expected the C++ PJRT adapter")
        result["capacity"] = [int(match[1]), int(match[2])]
        result["transfers"] = match[3]
        if args.transfers and match[3] != args.transfers:
            raise ValueError(f"Expected PJRT transfers {args.transfers}, got {match[3]}")
    for tag in ("initial", "final"):
        pe, press = re.search(rf"^CURATOR_{tag} (\S+) (\S+)", log, re.M).groups()
        result[tag] = dict(energy_eV=float(pe), pressure_bar=float(press))
        if not np.isfinite(list(result[tag].values())).all():
            raise ValueError(f"Non-finite thermodynamic output in {folder}")
    print(json.dumps(result), flush=True)
    return result


def _read_dump(path, step, n):
    with path.open() as f:
        header = [f.readline().strip() for _ in range(9)]
        if (header[:4] != ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(n)]
                or not header[4].startswith("ITEM: BOX BOUNDS ")
                or header[8] != "ITEM: ATOMS id type xu yu zu fx fy fz"):
            raise ValueError(f"Unexpected dump header in {path}")
        box = np.loadtxt(header[5:8])
        frame = np.loadtxt(f, ndmin=2)
    if (frame.shape != (n, 8) or n < 1 or len(np.unique(frame[:, 0])) != n
            or not np.isfinite(frame).all() or not np.isfinite(box).all()):
        raise ValueError(f"Invalid trajectory in {path}")
    return box, frame


def compare(args, trial, pair, dtype):
    differences = {}
    for tag in ("initial", "final"):
        step = 0 if tag == "initial" else args.warmup + args.steps * args.blocks
        (box_a, a), (box_b, b) = (
            _read_dump(args.output / f"{trial:02}-{key}" / f"{tag}.dump", step, pair[key]["atoms"])
            for key in ("kokkos", "pjrt")
        )
        np.testing.assert_allclose(box_a, box_b, rtol=0, atol=1.e-10)
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        errors = {key: abs(pair["kokkos"][tag][key] - pair["pjrt"][tag][key]) for key in pair["pjrt"][tag]}
        errors.update(max_position_A=float(abs(a[:, 2:5] - b[:, 2:5]).max()),
                      max_force_eV_A=float(abs(a[:, 5:] - b[:, 5:]).max()))
        if tag == "initial":
            # The same starting geometry must match before reporting a speedup.
            # Trajectories can diverge, so report final differences separately.
            tol = 1.e-4 if dtype == "float32" else 1.e-9
            np.testing.assert_allclose(a[:, 2:5], b[:, 2:5], rtol=0, atol=1.e-10)
            np.testing.assert_allclose(a[:, 5:], b[:, 5:], rtol=tol, atol=tol)
            if errors["energy_eV"] > tol * len(a):
                raise ValueError("Different starting potential energies")
            np.testing.assert_allclose(pair["pjrt"][tag]["pressure_bar"], pair["kokkos"][tag]["pressure_bar"],
                                       rtol=tol, atol=0.1 if dtype == "float32" else 1.e-6)
        differences[tag] = errors
    return differences


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark(args):
    os.environ.update(JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu")
    from curator.simulate.lammps_package import export_lammps_package

    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.data, args.output / "system.data")
    plugin = Path(os.environ["CURATOR_PJRT_PLUGIN"]).resolve()
    hashes = {name: _sha256(path) for name, path in (
        ("system", args.output / "system.data"), ("kokkos", args.kokkos), ("pjrt", args.pjrt), ("plugin", plugin)
    )}
    metadata, rows, checks, ratios = {}, [], [], []
    for trial in range(args.trials):
        pair = {}
        for backend in (("pjrt", "kokkos") if trial % 2 else ("kokkos", "pjrt")):
            if not trial:
                options = {}
                source = args.checkpoint
                if backend == "pjrt":
                    options["max_atoms"], options["max_edges"] = rows[0]["capacity"]
                    # Freeze calibration, model spec and parameters even if a
                    # concurrent training job updates the original checkpoint.
                    source = args.output / "kokkos" / metadata["kokkos"]["payload"]["path"]
                manifest = export_lammps_package(
                    source, args.output / backend, species=args.elements,
                    backend="jax" if backend == "kokkos" else backend, **options,
                )
                metadata[backend] = json.loads(manifest.read_text())
                if backend == "pjrt":
                    for key in ("parameter_sha256", "family", "dtype", "cutoff", "cutoffs", "species", "model_species"):
                        if metadata["kokkos"][key] != metadata["pjrt"][key]:
                            raise ValueError(f"Mismatched {key}")
            row = run(args, backend, trial)
            if rows and row["capacity"] != rows[0]["capacity"]:
                raise ValueError("Graph capacity changed between runs")
            rows.append(row)
            pair[backend] = row
        checks.append(compare(args, trial, pair, metadata["pjrt"]["dtype"]))
        ratios.append(pair["pjrt"]["steps_per_s"] / pair["kokkos"]["steps_per_s"])
    rates = {key: float(np.median([row["steps_per_s"] for row in rows if row["backend"] == key]))
             for key in metadata}
    summary = dict(steps_per_s=rates, speedup=rates["pjrt"] / rates["kokkos"],
                   paired_speedup=ratios, median_paired_speedup=float(np.median(ratios)),
                   max_atoms=rows[0]["capacity"][0], max_edges=rows[0]["capacity"][1])
    output = dict(summary=summary, runs=rows, differences=checks, args=vars(args),
                  plugin=str(plugin), sha256=hashes, xla_flags=os.getenv("XLA_FLAGS", ""),
                  parameter_sha256=metadata["pjrt"]["parameter_sha256"])
    (args.output / "results.json").write_text(json.dumps(output, indent=2, default=str, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "output", "kokkos", "pjrt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--elements", nargs="+", required=True)
    parser.add_argument("--replicate", type=int, nargs=3, default=(1, 1, 1))
    parser.add_argument("--tilt", type=float, nargs=3, metavar=("XY", "XZ", "YZ"))
    parser.add_argument("--rebuild", action="store_true", help="force neighbor reconstruction every step")
    parser.add_argument("--transfers", choices=("cuda_stream", "pjrt_host"),
                        help="require a particular PJRT transfer path")
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--timestep", type=float, default=0.00001)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--trials", type=int, default=4)
    args = parser.parse_args()
    if min(*args.replicate, args.warmup, args.steps, args.blocks, args.trials, args.timestep) <= 0:
        parser.error("replication factors, times and iteration counts must be positive")
    plugin = Path(os.getenv("CURATOR_PJRT_PLUGIN", ""))
    if not plugin.is_absolute() or not plugin.is_file():
        parser.error("set CURATOR_PJRT_PLUGIN to the absolute path of the CUDA PJRT plugin")
    device = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if not device or device == "-1" or "," in device:
        parser.error("expose one idle GPU through CUDA_VISIBLE_DEVICES")
    if not np.isfinite([args.timestep, args.skin, *(args.tilt or ())]).all() or args.skin < 0:
        parser.error("expected finite input settings and non-negative skin")
    benchmark(args)


if __name__ == "__main__":
    main()
