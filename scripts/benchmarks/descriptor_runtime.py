"""Single-GPU fixed-CSR replay for trusted Curator local descriptor exports.

Example (from the repository root):
    python -m scripts.benchmarks.descriptor_runtime model.pth atoms.data \
        --specorder Li Fe P O --warmup 10 --steps 100 --output times.json

The benchmark replays fixed-cell frames. It performs no time integration,
neighbor rebuilds, ghost communication or LAMMPS write-back.
Compare --neighbors exact and --neighbors full with the same --skin 0.3.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from ase import units
from ase.data import atomic_numbers
from ase.geometry import find_mic
from ase.io import read
from ase.io.trajectory import Trajectory
import numpy as np
import torch

from curator.core.artifacts import git_revision
from curator.core.index import file_fingerprint
from curator.core.topology import native_edges
from curator.data import properties as p
from curator.model import ACE, CACE, MTP, NEP
from curator.model import ace_backend, cace_backend, dpa4c_backend, mtp_backend, nep_backend
from curator.model.dpa4c import DPA4C
from curator.model.descriptor.cdesc import energy_transform
from curator.model.descriptor.native import build_csr


def read_frames(path, count, specorder):
    if path.suffix == ".data":
        if count != 1 or not specorder:
            raise ValueError("LAMMPS .data requires --frames 1 and --specorder in atom-type order")
        try:
            mapping = {i: atomic_numbers[symbol] for i, symbol in enumerate(specorder, 1)}
            atoms = read(path, format="lammps-data", Z_of_type=mapping, units="metal", atom_style="atomic")
        except KeyError as exc:
            raise ValueError(f"invalid or incomplete --specorder at {exc}") from exc
        return [atoms]
    if path.suffix != ".traj" or specorder:
        raise ValueError("Use an ASE .traj or a LAMMPS .data with --specorder")
    with Trajectory(path) as trajectory:
        if not 0 < count <= len(trajectory):
            raise ValueError("requested frame count is outside the trajectory")
        return [trajectory[i] for i in range(count)]


@dataclass
class Frame:
    rows: torch.Tensor
    centers: torch.Tensor
    neighbors: torch.Tensor
    diff: torch.Tensor


@dataclass
class Replay:
    rows: torch.Tensor
    edge: torch.Tensor
    centers: torch.Tensor
    neighbors: torch.Tensor
    types: torch.Tensor
    base_diff: torch.Tensor
    motion: torch.Tensor
    volume: float
    skin: float
    cutoff: float
    neighbor_mode: str = "exact"

    @property
    def compact(self):
        return self.neighbor_mode == "exact" and self.skin > 0

    def to(self, device):
        return Replay(**{k: v.to(device) if torch.is_tensor(v) else v for k, v in vars(self).items()})

    def geometry(self, step):
        displacement = self.motion[step % len(self.motion)]
        # Kokkos computes differences before rounding the vector to FP32.
        diff = (self.base_diff + (displacement[self.neighbors] - displacement[self.centers])).float()
        if not self.compact:
            return Frame(self.rows, self.centers, self.neighbors, diff)
        # The fixed skin list is a superset. Compact the exact rows on every
        # force call, preserving empty centers and the original neighbor order.
        active = diff.square().sum(1).sqrt() < self.cutoff
        prefix = torch.cat((self.rows[:1], active.cumsum(0, dtype=self.rows.dtype)))
        keep = active.nonzero(as_tuple=True)[0]
        return Frame(prefix[self.rows], self.centers[keep], self.neighbors[keep], diff[keep])


def prepare(frames, rep, skin=None, *, neighbors="exact"):
    if neighbors not in ("exact", "full"):
        raise ValueError("neighbors must be exact or full")
    initial = frames[0]
    n = len(initial)
    if not n:
        raise ValueError("empty configuration")
    species = {name: i for i, name in enumerate(rep.species)}
    symbols = initial.get_chemical_symbols()
    if not set(symbols).issubset(species):
        raise ValueError("configuration includes a species absent from the model")
    types = torch.tensor([species[name] for name in symbols], dtype=torch.long)
    cell, pbc = initial.cell.array, initial.pbc
    motion = [np.zeros_like(initial.positions)]
    for frame in frames[1:]:
        if (not np.array_equal(frame.numbers, initial.numbers) or not np.array_equal(frame.pbc, pbc)
                or not np.allclose(frame.cell.array, cell, rtol=0., atol=1e-10)):
            raise ValueError("replay requires fixed atom ordering, cell and periodicity")
        # Keep every atom in its first-frame image, even across a wrapped boundary.
        motion.append(find_mic(frame.positions - initial.positions, cell, pbc)[0])
    motion = np.stack(motion)
    margin = 2. * np.linalg.norm(motion, axis=-1).max()
    if skin is None:
        skin = max(float(margin), .3) if neighbors == "full" else float(margin)
    if not np.isfinite(skin) or skin < margin:
        raise ValueError("fixed-CSR skin must cover twice the largest atom displacement")
    if not np.isfinite(motion).all() or not np.isfinite(initial.positions).all():
        raise ValueError("replay requires finite coordinates")

    pos = initial.get_positions(wrap=True)
    cutoff = float(np.float32(max(rep.cutoff, getattr(rep, "angular_cutoff", 0.))))
    edge, shifts = native_edges(pos, cell, pbc, cutoff + skin, num_threads=1)
    rows, centers, neighbor_idx, order = build_csr(torch.from_numpy(edge), n, n)
    if order is not None:
        raise RuntimeError("native_edges must return center-sorted rows")
    if isinstance(rep, NEP):
        if max(n, len(edge)) > torch.iinfo(torch.int32).max:
            raise ValueError("NEP explicit rows require int32 indices")
        rows, centers, neighbor_idx = rows.int(), centers.int(), neighbor_idx.int()
    base = pos[edge[:, 1]] - pos[edge[:, 0]] + shifts @ cell
    return Replay(rows, torch.from_numpy(edge), centers, neighbor_idx, types,
                  torch.from_numpy(base), torch.from_numpy(motion),
                  abs(float(np.linalg.det(cell))), skin, cutoff, neighbors)


def bind_native(rep, graph):
    """Bind contiguous data and scalar settings before the measured loop."""
    kernel = bind_edge_kernel(rep, len(graph.types), graph.edge, graph.base_diff.float(), graph.types)
    return lambda frame: kernel(frame, graph.types)


def bind_edge_kernel(rep, n, edge, diff, types):
    """Bind weights once. Local CSR rows may reference ghost atom types."""
    data = {p.edge_idx: edge, p.edge_diff: diff, p.atomic_types: types}
    if isinstance(rep, MTP):
        backend = mtp_backend._NATIVE_BACKEND
        reason = backend.support_reason(rep, data, n)
        if reason:
            raise ValueError(reason)
        kernel = backend._load_extension().evaluate_edges
        basis = rep.embeddings["radial"].basis
        args = (basis.bessel_weights.contiguous(), rep.linear_coefficients.contiguous(),
                rep.atomic_bias.contiguous(), *backend._packed(rep), n, rep.cutoff,
                basis.prefactor, rep.cutoff_power, rep.avg_num_neighbors.item(), rep.n_max,
                rep.cutoff_fn_name == "cosine", (), True)

        def run(frame, types):
            return kernel(frame.rows, frame.centers, frame.neighbors, frame.diff, types, *args)
    elif isinstance(rep, NEP):
        reason = nep_backend._support_reason(rep, data)
        if reason:
            raise ValueError(reason)
        kernel = nep_backend._compile_extension().evaluate_edges
        rows = torch.arange(n, device=types.device, dtype=torch.int32)
        weights = [v.contiguous() for v in nep_backend._weights(rep)]
        weights[6] = weights[6].reshape(1)  # CDESC atomic bias
        args = (*weights, n, rep.cutoff, rep.angular_cutoff, rep.avg_num_neighbors.item(),
                rep.l_max, rep.include_q_222, rep.include_q_1111, rep.typewise_network, True)

        def run(frame, types):
            return kernel(frame.rows[:-1], rows, frame.centers, frame.neighbors,
                          frame.diff, types, *args)[:2]
    else:
        if isinstance(rep, ACE):
            backend = ace_backend._NATIVE_BACKEND
            args = (rep.linear_coefficients, rep.atomic_bias, n)
        elif isinstance(rep, CACE):
            backend = cace_backend._NATIVE_BACKEND
            args = (n, rep.element_embedding.weight, rep.radial_mixing, rep.atomic_bias,
                    tuple(rep.readout.parameters()))
        elif isinstance(rep, DPA4C):
            backend = dpa4c_backend._NATIVE_BACKEND
            args = (n,)
        else:
            raise ValueError(f"Unsupported local descriptor {type(rep).__name__}")
        reason = backend.support_reason(rep, data, n)
        if reason:
            raise ValueError(reason)

        def run(frame, types):
            return backend._extension_forward(
                rep, frame.rows, frame.centers, frame.neighbors, frame.diff, types, *args, edge_only=True
            )[:2]

    return run


def bind_reference(rep, graph):
    """Use each model's own radial basis, cutoff and energy readout."""
    if isinstance(rep, (ACE, MTP)):
        evaluate = rep._reference_from_geometry
        args = (rep.linear_coefficients, rep.atomic_bias)
    elif isinstance(rep, NEP):
        evaluate = rep._reference_atomic_outputs
        args = (*nep_backend._weights(rep), rep.avg_num_neighbors)
    elif isinstance(rep, (CACE, DPA4C)):
        evaluate = rep._reference_from_geometry
        args = ()
    else:
        raise ValueError(f"Unsupported local descriptor {type(rep).__name__}")

    def run(frame):
        edge = torch.stack((frame.centers, frame.neighbors), 1).long() if graph.compact else graph.edge
        with torch.enable_grad():
            x = frame.diff.detach().requires_grad_()
            energy = evaluate(edge, x, graph.types, len(graph.types), *args)[0]
            grad, = torch.autograd.grad(energy.sum(), x)
        return energy.detach(), grad

    return run


def edge_counts(frame, rep):
    """Count directed edges outside the timed loop, including strict cutoff checks."""
    distance = frame.diff.square().sum(1).sqrt()

    def inside(cutoff):
        return int(((distance > 0) & (distance < cutoff)).sum().item())

    radial = inside(rep.cutoff)
    counts = {"processed_edges": len(distance), "radial_edges": radial, "active_edges": radial}
    if hasattr(rep, "angular_cutoff"):
        angular = inside(rep.angular_cutoff)
        counts.update(angular_edges=angular, active_edges=max(radial, angular))
    return counts


def outputs(raw, frame, scale, shifts, mode, volume):
    # Match pair_curator_desc_kokkos: calibrate each atom and edge in
    # float32 before the double-precision scatter and global reductions.
    atomic, grad = raw
    energy = (scale * atomic + shifts).sum(dtype=torch.float64)
    grad = (scale * grad).double()
    force = grad.new_zeros(len(shifts), 3)
    force.index_add_(0, frame.centers, grad)
    force.index_add_(0, frame.neighbors, grad, alpha=-1)
    virial = pressure = None
    if mode != "ef":
        virial = -(frame.diff.double().T @ grad)
        if mode == "pressure":
            if volume <= 0.:
                raise ValueError("pressure requires a positive cell volume")
            # Configurational pressure only, positive in compression.
            pressure = (virial.trace() / (3 * volume * units.bar)).item()
    return energy, force, virial, pressure


def stats(samples):
    median, p95 = np.percentile(samples, (50, 95))
    return {"median": float(median), "p95": float(p95)}


def measure(graph, kernel, scale, shifts, mode, warmup, steps):
    for i in range(warmup):
        frame = graph.geometry(i)
        outputs(kernel(frame), frame, scale, shifts, mode, graph.volume)
    stamps = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(steps)]
    for row in stamps:
        for event in row:
            event.record()  # create lazy CUDA events outside the timed region
    torch.cuda.synchronize()
    if graph.base_diff.is_cuda:
        free, total = torch.cuda.mem_get_info()
        if total - free >= 18 * (1 << 30) or free < 8 * (1 << 30):
            raise RuntimeError("insufficient GPU headroom after warmup")
    torch.cuda.reset_peak_memory_stats()
    host = []
    start = perf_counter()
    for i, (begin, geometry, descriptor, end) in enumerate(stamps):
        t = perf_counter()
        begin.record()
        frame = graph.geometry(i)
        geometry.record()
        raw = kernel(frame)
        descriptor.record()
        _, _, _, pressure = outputs(raw, frame, scale, shifts, mode, graph.volume)
        del raw
        end.record()
        host.append((perf_counter() - t) * 1.e3)
    torch.cuda.synchronize()
    wall = (perf_counter() - start) * 1.e3
    intervals = {"geometry": (0, 1), "operator": (1, 2), "output": (2, 3), "step": (0, 3)}
    return {
        "cuda_event_ms": {key: stats([row[a].elapsed_time(row[b]) for row in stamps])
                          for key, (a, b) in intervals.items()},
        "host_submit_ms": stats(host), "wall_ms_per_step": wall / steps,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "last_configurational_pressure_bar": pressure,
    }


def guard():
    requested = float(os.getenv("CURATOR_GPU_FRACTION", "0.45"))
    if not 0. < requested <= .55:
        raise ValueError("CURATOR_GPU_FRACTION must be in (0, 0.55]")

    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()

    if any(pid.strip() != str(os.getpid()) for pid in query("compute-apps", "pid")):
        raise RuntimeError("this benchmark requires an idle GPU")
    devices = query("gpu", "memory.total,memory.used")
    if len(devices) != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("this benchmark requires one CUDA device")
    total, used = map(int, devices[0].split(","))
    limit = min(13 * 1024, total - used - 8192, 17 * 1024 - used)
    if limit <= 0:
        raise RuntimeError("insufficient GPU memory headroom")
    fraction = min(requested, limit / total)
    torch.cuda.set_per_process_memory_fraction(fraction)
    return torch.device("cuda"), fraction


@torch.no_grad()
def trial(graph, rep, scale, offsets, backend, modes, warmup, steps):
    shifts = offsets[graph.types]
    run = bind_native(rep, graph) if backend == "native" else bind_reference(rep, graph)
    # Copy comparison outputs to the host outside the measured loops.
    snapshots, summary = [], []
    for step in range(len(graph.motion)):
        frame = graph.geometry(step)
        values = outputs(run(frame), frame, scale, shifts, "virial", graph.volume)
        snapshots.append(tuple(x.cpu() for x in values[:3]))
        e, f, v = snapshots[-1]
        summary.append({**edge_counts(frame, rep), "energy_eV": e.item(),
                        "max_force_eV_per_A": f.norm(dim=1).max().item(), "virial_eV": v.tolist()})
        del values, frame
    timings = {mode: measure(graph, run, scale, shifts, mode, warmup, steps) for mode in modes}
    return {"frames": summary, "timings": timings}, snapshots


def comparison(left, right):
    errors = [[(x - y).abs().max().item() for x, y in zip(a, b, strict=True)]
              for a, b in zip(left, right, strict=True)]
    return dict(zip(("energy_eV", "force_component_eV_per_A", "virial_component_eV"),
                    np.max(errors, axis=0).tolist(), strict=True))


def benchmark(args):
    frames = read_frames(args.input, args.frames, args.specorder)
    modes = ("ef", "virial", "pressure") if args.mode == "all" else (args.mode,)
    backends = ("native", "reference") if args.backend == "both" else (args.backend,)
    results, snapshots = {}, []
    torch.set_float32_matmul_precision("highest")
    for backend in backends:
        device, fraction = guard()
        model = torch.load(args.model, weights_only=False, map_location="cpu").eval().requires_grad_(False)
        scale, offsets = energy_transform(model)
        rep = model.representation
        if backend == backends[0]:
            graph = prepare(frames, rep, args.skin, neighbors=args.neighbors)
            if "pressure" in modes and graph.volume <= 0.:
                raise ValueError("pressure requires a positive cell volume")
            metadata = {"model": type(rep).__name__, "species": rep.species, "cutoff_A": graph.cutoff,
                        "neighbors": graph.neighbor_mode, "radial_cutoff_A": rep.cutoff,
                        "angular_cutoff_A": getattr(rep, "angular_cutoff", None),
                        "atoms": len(graph.types), "edges": len(graph.centers), "skin_A": graph.skin,
                        "volume_A3": graph.volume, "specorder": args.specorder}
        results[backend], saved = trial(
            graph.to(device), rep.to(device), scale.to(device), offsets.to(device),
            backend, modes, args.warmup, args.steps,
        )
        snapshots.append(saved)
        results[backend]["gpu_fraction"] = fraction
        del model, rep, scale, offsets
        gc.collect()
        torch.cuda.empty_cache()
    return {
        **metadata, "revision": git_revision(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "inputs": file_fingerprint([args.model, args.input]), "dtype": "float32",
        "reduction_dtype": "float64",
        "warmup_per_mode": args.warmup, "steps_per_mode": args.steps,
        "results": results, "max_abs_difference": comparison(*snapshots) if len(snapshots) == 2 else None,
        "timing_scope": [
            "Preloaded frames and fixed directed CSR. Excludes I/O, graph construction, compilation, "
            "parameter packing, transfers, integration, communication and LAMMPS write-back.",
            "Native uses edge kernels without atomic scatter (int64 CSR, NEP int32 explicit rows). "
            "CACE uses Torch for its readout and descriptor derivative. Atom types are fixed "
            "and periodic images use local atom IDs.",
            ("Geometry includes compaction and synchronization for the exact edge count."
             if graph.compact else
             "Geometry reuses the full CSR and updates only displacement vectors. "
             "Both evaluators apply their own cutoffs."),
            "The edges field counts directed candidates. Each frame lists processed_edges sent to "
            "the evaluator and active_edges with positive distances below at least one cutoff. "
            "These counts are collected outside the timed loops.",
            "Both paths scale FP32 atomic energies and edge gradients before FP64 reductions. "
            "Output includes Torch force scatter and device energy sum on every step. Kokkos "
            "only tallies energy on request and can reduce it to the host.",
            "CUDA events measure stream intervals including launch gaps, not isolated kernel execution. "
            "Host submission includes Python and instrumentation. Wall time includes final synchronization.",
            "Torch forms a full virial matrix. Pressure reads one scalar per step and omits kinetic "
            "pressure. Kokkos reduces six components for the host when global virial is requested.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="trusted FP32 NeuralNetworkPotential .pth")
    parser.add_argument("input", type=Path, help="ASE .traj or atomic LAMMPS .data in metal units")
    parser.add_argument("--specorder", nargs="+", help="LAMMPS species in type-ID order")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--neighbors", choices=("exact", "full"), default="exact",
                        help="compact the skin list per step (default) or reuse all candidate edges")
    parser.add_argument("--skin", type=float,
                        help="margin in Å. If omitted, infer from motion and use at least 0.3 Å for full")
    parser.add_argument("--backend", choices=("native", "reference", "both"), default="both")
    parser.add_argument("--mode", choices=("ef", "virial", "pressure", "all"), default="all")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.frames, args.steps, args.warmup) < 1:
        parser.error("frames, warmup and steps must be positive")
    if args.output.resolve() in (args.model.resolve(), args.input.resolve()):
        parser.error("the output path must differ from both input files")
    report = benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
