"""Generate and summarize matched LAMMPS NVE runs without launching a GPU.

Run 'python -m scripts.benchmarks.lammps_runtime --help' from the checkout.
Use an empty directory for each run. The caller chooses the LAMMPS binary,
device, launch options and resource limits. Only load trusted model files.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from curator.simulate.lammps_package import read_manifest

GEOMETRY_INTERVAL = 500


def _quoted(path):
    value = str(Path(path).resolve(strict=True))
    if any(c in value for c in '"$\r\n'):
        raise ValueError("Unsupported character in LAMMPS input path")
    return f'"{value}"'


def nve_input(data, model, species, *, control=False, mode="production", warmup=50,
              steps=100, windows=11, temperature=50., timestep=.00025, skin=.3):
    """The first run is warmup. Remaining runs continue without new setup."""
    if min(steps, windows, warmup) <= 0:
        raise ValueError("Steps, windows and warmup must be positive")
    if not (temperature > 0 and timestep > 0 and skin >= 0 and
            all(math.isfinite(x) for x in (temperature, timestep, skin))):
        raise ValueError("Invalid NVE settings")
    if mode not in {"ef", "pressure", "production", "drift"}:
        raise ValueError("Unknown output protocol")
    if not species or not all(s.isalpha() and s.isascii() for s in species):
        raise ValueError("Expected element symbols")
    pair = (f"pair_style mliap unified {_quoted(model)} 0\npair_coeff * *"
            if control else f"pair_style curator\npair_coeff * * {_quoted(model)}")
    lines = [
        "units metal", "atom_style atomic", "boundary p p p", "newton on",
        f"read_data {_quoted(data)}", f"{pair} {' '.join(species)}",
        f"neighbor {skin} bin", "neigh_modify every 1 delay 0 check yes",
        f"velocity all create {temperature} 3407 mom yes rot no dist gaussian",
        f"timestep {timestep}", "fix integrate all nve",
    ]
    if mode == "production":
        lines += ["thermo_style custom step temp pe ke etotal press", "thermo 100",
                  "dump output all custom 200 atoms.dump id type x y z fx fy fz",
                  "dump_modify output sort id"]
    elif mode == "drift":
        lines += ["thermo_style custom step temp pe ke etotal press", "thermo 10",
                  f"dump geometry all custom {GEOMETRY_INTERVAL} geometry.dump id type x y z",
                  "dump_modify geometry sort id format float %.16g"]
    elif mode == "pressure":
        lines += ["compute q all pressure NULL pair",
                  "thermo_style custom step pe " + " ".join(f"c_q[{i}]" for i in range(1, 7)), "thermo 1"]
    else:
        lines += ["thermo_style custom step pe", "thermo 1"]
    lines += ["thermo_modify format float %.16g", f"run {warmup}"]
    lines += [f"run {steps} pre no"] * windows
    return "\n".join(lines) + "\n"


def summarize(log, *, steps, windows, timestep):
    """Report distribution of window averages. LAMMPS timers can overlap."""
    if steps <= 0 or windows <= 0 or not math.isfinite(timestep) or timestep <= 0:
        raise ValueError("Invalid LAMMPS timing settings")
    text = Path(log).read_text()
    matches = list(re.finditer(
        r"^Loop time of (\S+) on \d+ procs for (\d+) steps with (\d+) atoms", text, re.M
    ))
    if len(matches) != windows + 1 or "ERROR:" in text:
        raise ValueError("Incomplete or failed LAMMPS run")
    samples, sections = [], {}
    atoms = int(matches[0][3])
    for i, match in enumerate(matches[1:], start=1):
        if int(match[2]) != steps or int(match[3]) != atoms or atoms <= 0:
            raise ValueError("Unexpected atom count or window length")
        samples.append(float(match[1]) * 1000 / steps)
        end = matches[i + 1].start() if i < windows else len(text)
        for name, value in re.findall(r"^(Pair|Neigh|Comm|Output|Modify|Other)\s*\|[^|]*\|\s*(\S+)\s*\|",
                                      text[match.end():end], re.M):
            sections.setdefault(name, []).append(float(value) * 1000 / steps)
    if not np.all(np.isfinite(samples)) or min(samples) <= 0:
        raise ValueError("Invalid LAMMPS loop times")
    report = dict(atoms=atoms, steps_per_window=steps, windows=windows,
                  warmup_steps=int(matches[0][2]), window_ms_per_step=samples,
                  median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)),
                  section_medians_ms={k: float(np.median(v)) for k, v in sections.items()})
    trajectory = {}
    active = False
    for line in text.splitlines():
        fields = line.split()
        if fields[:2] == ["Step", "Temp"]:
            active = fields[2:] == ["PotEng", "KinEng", "TotEng", "Press"]
        elif line.startswith("Loop time"):
            active = False
        elif active and len(fields) == 6 and fields[0].isdigit():
            trajectory[int(fields[0])] = (float(fields[4]) / atoms, float(fields[1]))
    if trajectory:
        if min(trajectory) != 0 or max(trajectory) != report["warmup_steps"] + steps * windows:
            raise ValueError("Incomplete NVE thermo output")
        times = np.asarray(list(trajectory)) * timestep
        energy, temperature = np.asarray(list(trajectory.values())).T
        if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(temperature)):
            raise ValueError("Non-finite total energy or temperature")
        report["nve"] = dict(samples=len(times), ps=float(times[-1] - times[0]),
                             temperature_K=dict(initial=float(temperature[0]), final=float(temperature[-1]),
                                                min=float(temperature.min()), max=float(temperature.max())),
                             max_delta_eV_per_atom=float(np.max(abs(energy - energy[0]))),
                             endpoint_delta_eV_per_atom=float(energy[-1] - energy[0]),
                             slope_eV_per_atom_ps=float(np.polyfit(times, energy, 1)[0]))
    return report


def summarize_contacts(path, *, atoms, cutoff, last_step):
    """Check all sampled periodic contacts, including coincident distinct atoms."""
    from ase.io import iread
    from ase.neighborlist import neighbor_list

    closest = step = None
    samples = 0
    for frame in iread(path, format="lammps-dump-text"):
        current = frame.info["timestep"]
        if len(frame) != atoms or current != GEOMETRY_INTERVAL * samples or current > last_step:
            raise ValueError("Unexpected atom count or timestep in geometry.dump")
        if not np.isfinite(frame.positions).all():
            raise ValueError("Non-finite positions in geometry.dump")
        distances = neighbor_list("d", frame, cutoff)
        if distances.size and (closest is None or distances.min() < closest):
            closest, step = float(distances.min()), int(current)
        samples += 1
    if samples != last_step // GEOMETRY_INTERVAL + 1:
        raise ValueError("Incomplete geometry.dump")
    return dict(samples=samples, search_radius_A=cutoff, minimum_distance_A=closest, step=step)


def prepare(args, *, metadata=None):
    from curator.simulate.lammps_package import manifest_path, validate_capabilities

    if metadata is None:
        metadata = read_manifest(args.package)
    validate_capabilities(metadata, required_outputs=("energy", "forces", "virial"))
    model = manifest_path(args.package)
    species = metadata["species"]
    if args.control is not None:
        import torch
        from .descriptor_mliap import DescriptorMLIAP
        from curator.model.descriptor.cdesc import export_cdesc
        from tempfile import TemporaryDirectory

        if metadata["backend"] != "native_cuda":
            raise ValueError("The same-kernel ML-IAP control requires a native package")
        source = torch.load(args.control, map_location="cpu", weights_only=False)
        with TemporaryDirectory() as scratch:
            raw = Path(scratch) / "model.cdesc"
            export_cdesc(source, raw)
            if raw.read_bytes() != (model.parent / metadata["payload"]["path"]).read_bytes():
                raise ValueError("The control model differs from the native payload or calibration")
        model = args.directory / "control.pt"
        wrapper = DescriptorMLIAP(source, species)
        with model.open("xb") as file:
            torch.save(wrapper, file)
    return nve_input(args.data, model, species, control=args.control is not None, mode=args.mode,
                     warmup=args.warmup, steps=args.steps, windows=args.windows,
                     temperature=args.temperature, timestep=args.timestep, skin=args.skin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    generate = sub.add_parser("prepare")
    generate.add_argument("package", type=Path)
    generate.add_argument("data", type=Path)
    generate.add_argument("--control", type=Path, help="Trusted matching FP32 .pth for the ML-IAP control")
    generate.add_argument("--mode", choices=("ef", "pressure", "production", "drift"), default="production")
    generate.add_argument("--warmup", type=int, default=50)
    generate.add_argument("--steps", type=int, default=100)
    generate.add_argument("--windows", type=int, default=11)
    generate.add_argument("--temperature", type=float, default=50.)
    generate.add_argument("--timestep", type=float, default=.00025, help="ps")
    generate.add_argument("--skin", type=float, default=.3, help="Angstrom")
    sub.add_parser("summarize")
    args = parser.parse_args()
    directory = args.directory
    if args.action == "prepare":
        directory.mkdir(exist_ok=True, parents=True)
        if any(directory.iterdir()):
            parser.error("Use an empty output directory")
        metadata = read_manifest(args.package)
        script = prepare(args, metadata=metadata)
        (directory / "bench.in").write_text(script)
        settings = dict(vars(args), cutoff=metadata["cutoff"])
        (directory / "settings.json").write_text(json.dumps(settings, default=str, indent=2) + "\n")
    else:
        settings = json.loads((directory / "settings.json").read_text())
        result = summarize(directory / "log.lammps", steps=settings["steps"],
                           windows=settings["windows"], timestep=settings["timestep"])
        if result["warmup_steps"] != settings["warmup"]:
            raise ValueError("Unexpected warmup length")
        if settings["mode"] in {"production", "drift"} and "nve" not in result:
            raise ValueError("Missing NVE thermo output")
        if settings["mode"] == "drift" and "cutoff" in settings:
            last = settings["warmup"] + settings["windows"] * settings["steps"]
            result["contacts"] = summarize_contacts(directory / "geometry.dump", atoms=result["atoms"],
                                                     cutoff=settings["cutoff"], last_step=last)
        print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
