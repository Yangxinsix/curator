r"""Single-node CDESC scaling and correctness checks. Python 3.9+, standard library only.

Inside an allocated job, for example:
  python3 lammps_multigpu.py --model /path/model.json --data /path/box.data --out run1 \
    --command 'mpirun -np {ranks} /path/lmp -k on g {ranks} -sf kk -pk kokkos neigh half newton on gpu/aware off' \
    --mode check --confirm-cluster-job

Omit --confirm-cluster-job to generate inputs without launching anything. Use a
fresh --out for each run. Use --mode scale with a larger fixed-size box.
LAMMPS data must have masses, consecutive IDs and types in manifest species order.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
from types import SimpleNamespace


BAR_A3_PER_EV = 1.6021765e6  # LAMMPS metal. Tensor order: xx yy zz xy xz yz.
COLUMNS = "id type proc xu yu zu vx vy vz fx fy fz c_e c_s[1] c_s[2] c_s[3] c_s[4] c_s[5] c_s[6]"
MIGRATION_STEPS = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cases(mode):
    return {"check": ("nve", "migration"), "scale": ("scale",),
            "both": ("nve", "migration", "scale")}[mode]


def lammps_input(cfg, case, ranks):
    setup = f'read_data "{cfg.data}"'
    integrate = f"""velocity all create {cfg.temperature} 3407 mom yes rot no dist gaussian loop all
fix integrate all nve"""
    if case == "migration":
        # Start with two atoms in the same x partition, interacting across y.
        # Move atom 1 across x=Lx/2 and y=0, forcing migration and a periodic wrap.
        r = cfg.cutoff
        setup = f"""processors {ranks} 1 1
region box block 0 {8*r} 0 {4*r} 0 {4*r} units box
create_box {len(cfg.species)} box
create_atoms 1 single {3.90*r} {0.10*r} {2*r} units box
create_atoms {min(2, len(cfg.species))} single {3.55*r} {3.80*r} {2.15*r} units box
mass * 1.0"""
        integrate = f"""group moving id 1
fix sweep moving move linear {0.06*r/cfg.timestep} {-0.04*r/cfg.timestep} 0 units box"""
    common = f"""units metal
atom_style atomic
atom_modify sort {2 if case == "nve" else 0} 0.0
boundary p p p
newton on
{setup}
pair_style curator
pair_coeff * * "{cfg.model}" {' '.join(cfg.species)}
neighbor {cfg.skin} bin
timestep {cfg.timestep}
{integrate}
"""
    if case == "scale":
        return common + f"""neigh_modify every 1 delay 0 check yes
thermo {cfg.steps}
thermo_style custom step temp pe ke etotal press
thermo_modify format float %.17g
run {cfg.warmup}
""" + f"run {cfg.steps} pre no\n" * cfg.windows
    return common + f"""neigh_modify every {1 if case == 'migration' else 2} delay 0 check no
compute q all pressure NULL pair
compute e all pe/atom pair
compute s all stress/atom NULL pair
thermo 1
thermo_style custom step pe c_q[1] c_q[2] c_q[3] c_q[4] c_q[5] c_q[6] vol
thermo_modify format float %.17g
dump atoms all custom 1 atoms.dump {COLUMNS}
dump_modify atoms sort id format float %.17g
run {MIGRATION_STEPS if case == 'migration' else cfg.nve_steps}
"""


def prepare(cfg):
    require(cfg.ranks == sorted(set(cfg.ranks)) and cfg.ranks[0] == 1,
            "--ranks must be increasing and include the 1-rank baseline")
    for key in ("steps", "warmup", "windows", "nve_steps", "temperature", "timestep",
                "atol", "trajectory_atol", "position_atol"):
        value = getattr(cfg, key)
        require(math.isfinite(value) and value > 0, f"Invalid {key}")
    require(math.isfinite(cfg.skin) and cfg.skin >= 0, "Invalid skin")
    for key in ("model", "data"):
        path = Path(getattr(cfg, key)).resolve(strict=True)
        require(path.is_file() and not re.search(r'["$\r\n]', str(path)), f"Invalid path: {path}")
        setattr(cfg, key, str(path))
    model = json.loads(Path(cfg.model).read_text())
    require(model["backend"] == "native_cuda" and model["payload"]["format"] == "cdesc"
            and model["units"] == "metal", "Expected a native CUDA CDESC model.json in metal units")
    if cfg.ranks[-1] > 1:
        runtime = model.get("runtime", {})
        require(runtime.get("mpi") is True and runtime.get("mpi_single_node") is True,
                "Re-export a native_cuda package with single-node MPI support")
    cfg.species = model["species"]
    cfg.cutoff = model["cutoff"]
    require(isinstance(cfg.species, list) and cfg.species and
            all(re.fullmatch("[A-Z][a-z]?", s) for s in cfg.species), "Invalid species")
    require(math.isfinite(cfg.cutoff) and cfg.cutoff > 0, "Invalid cutoff")
    command = shlex.split(cfg.command)
    require("{ranks}" in cfg.command and not set(command) & {"-in", "-i", "-log", "-l"},
            "Use {ranks} in --command and let this script set input and log paths")
    root = Path(cfg.out).absolute()
    root.mkdir(parents=True, exist_ok=False)
    jobs = []
    for ranks in cfg.ranks:
        argv = [s.replace("{ranks}", str(ranks)) for s in command] + ["-in", "run.in"]
        for case in cases(cfg.mode):
            folder = root / f"r{ranks}" / case
            folder.mkdir(parents=True)
            (folder / "run.in").write_text(lammps_input(cfg, case, ranks))
            jobs.append((folder, argv))
    (root / "plan.json").write_text(json.dumps(vars(cfg), indent=2) + "\n")
    return jobs


def read_log(folder, ranks):
    log = (folder / "log.lammps").read_text()
    require(not re.search(r"^ERROR(?: on proc \d+)?:", log, re.M), f"LAMMPS failed in {folder}")
    require("Curator selected backend: native_cuda" in log, f"Missing native CUDA backend in {folder}")
    grid = re.search(r"(\d+) by (\d+) by (\d+) MPI processor grid", log)
    require(grid and math.prod(map(int, grid.groups())) == ranks, f"Wrong MPI grid in {folder}")
    require(not re.search(r"(?:^|\s)[+-]?(?:nan|inf(?:inity)?)(?:\s|$)", log, re.I),
            f"Non-finite value in {folder}")
    if ranks > 1:
        devices = re.findall(r"Curator native_cuda MPI rank (\d+)/(\d+) Kokkos device \d+ "
                             r"PCI ([\da-fA-F:.]+) \(gpu/aware off\)", log)
        require(sorted((int(i), int(n)) for i, n, _ in devices) == [(i, ranks) for i in range(ranks)]
                and len({pci.lower() for _, _, pci in devices}) == ranks,
                f"Missing or shared native CUDA devices in {folder}")
    return log


def timings(log, cfg, ranks):
    loops = re.findall(r"Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms", log)
    require(len(loops) == cfg.windows + 1, "Expected one warmup and all measured windows")
    atoms = int(loops[0][3])
    ms = []
    for index, (seconds, count, steps, size) in enumerate(loops):
        require(int(steps) == (cfg.steps if index else cfg.warmup)
                and int(count) == ranks and int(size) == atoms > 0, "Unexpected loop dimensions")
        elapsed = float(seconds) * 1000 / int(steps)
        require(math.isfinite(elapsed) and elapsed > 0, "Invalid loop time")
        if index:
            ms.append(elapsed)
    p50 = statistics.median(ms)
    p95 = statistics.quantiles(ms, n=20, method="inclusive")[-1] if len(ms) > 1 else p50
    return dict(atoms=atoms, ms_per_step=ms, p50_ms=p50, p95_ms=p95,
                katom_steps_per_s=atoms / p50)


def frames(folder, log, ranks, steps):
    lines = log.splitlines()
    header = next(i for i, s in enumerate(lines) if "PotEng" in s and "Volume" in s)
    thermo = lines[header+1:header+steps+2]
    chunks = (folder / "atoms.dump").read_text().split("ITEM: TIMESTEP\n")[1:]
    require(len(chunks) == len(thermo) == steps + 1, f"Missing frames in {folder}")
    result = []
    for step, (chunk, line) in enumerate(zip(chunks, thermo)):
        rows = chunk.splitlines()
        values = list(map(float, line.split()))
        require(len(values) == 9 and values[0] == int(rows[0]) == step and values[8] > 0
                and all(map(math.isfinite, values)), f"Invalid thermo at step {step}")
        require(rows[7] == "ITEM: ATOMS " + COLUMNS and int(rows[2]) == len(rows)-8 > 0,
                f"Bad dump in {folder}")
        atoms = {}
        for row in rows[8:]:
            fields = row.split()
            tag, kind, proc = map(int, fields[:3])
            data = list(map(float, fields[3:]))
            require(tag not in atoms and 0 <= proc < ranks and len(data) == 16
                    and all(map(math.isfinite, data)), f"Bad atom {tag} at step {step}")
            atoms[tag] = (kind, proc, data)
        ids = sorted(atoms)
        data = [atoms[i][2] for i in ids]
        # pressure(NULL,pair) * volume is the global virial. stress/atom has opposite sign.
        result.append(dict(
            ids=[(i, atoms[i][0]) for i in ids], owners=[atoms[i][1] for i in ids],
            position_A=[x for v in data for x in v[:3]], velocity_A_per_ps=[x for v in data for x in v[3:6]],
            forces_eV_per_A=[x for v in data for x in v[6:9]], atomic_energy_eV=[v[9] for v in data],
            atomic_virial_eV=[-x / BAR_A3_PER_EV for v in data for x in v[10:]],
            energy_eV=[values[1]], virial_eV=[p * values[8] / BAR_A3_PER_EV for p in values[2:8]],
        ))
    return result


def compare(reference, actual, cfg):
    """Maximum absolute errors. Normalize only global quantities for threshold checks."""
    require(len(reference) == len(actual) > 0, "Inconsistent step counts")
    errors = {"step0": {}, "trajectory": {}}
    passed = True
    for step, (ref, frame) in enumerate(zip(reference, actual)):
        require(ref["ids"] == frame["ids"] == reference[0]["ids"], "Atom IDs or types changed")
        group = errors["trajectory" if step else "step0"]
        for key in sorted(frame.keys() - {"ids", "owners"}):
            delta = max(abs(x-y) for x, y in zip(ref[key], frame[key]))
            require(math.isfinite(delta), f"Non-finite error in {key}")
            group[key] = max(group.get(key, 0), delta)
            limit = cfg.trajectory_atol if step else cfg.atol
            if key == "position_A":
                limit = cfg.position_atol * (10 if step else 1)
            if key == "velocity_A_per_ps":
                if step:  # Only matching initial velocities are a precondition.
                    continue
                limit = 1e-6
            if key in ("energy_eV", "virial_eV"):
                limit *= len(frame["ids"])
            passed &= delta <= limit
    return dict(passed=passed, max_abs=errors)


def summarize(root):
    cfg = SimpleNamespace(**json.loads((root / "plan.json").read_text()))
    report = {"passed": True}
    for case in cases(cfg.mode):
        report[case] = {}
        for ranks in cfg.ranks:
            folder = root / f"r{int(ranks)}" / case
            log = read_log(folder, ranks)
            if case == "scale":
                row = timings(log, cfg, ranks)
                baseline = report[case].get(1, row)
                require(row["atoms"] == baseline["atoms"], "Strong scaling changed total atoms")
                row["speedup"] = baseline["p50_ms"] / row["p50_ms"]
                row["efficiency"] = row["speedup"] / ranks
            else:
                steps = MIGRATION_STEPS if case == "migration" else cfg.nve_steps
                current = frames(folder, log, ranks, steps)
                if ranks == 1:
                    reference = current
                row = compare(reference, current, cfg)
                row["atoms"] = len(current[0]["ids"])
                if case == "migration":
                    first, last = current[0], current[-1]
                    row["owners"] = [frame["owners"] for frame in current]
                    require(row["atoms"] == 2 and first["position_A"][1] > 0 > last["position_A"][1]
                            and f"Neighbor list builds = {steps}\n" in log, "Missing wrap or rebuild")
                    if ranks > 1:
                        require(len(set(first["owners"])) == 1 and first["owners"] != last["owners"],
                                "Missing empty partition or migration")
                report["passed"] &= row["passed"]
            report[case][ranks] = row
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model", "data", "out", "command"):
        p.add_argument("--" + name)
    p.add_argument("--ranks", type=int, nargs="+", choices=[1, 2, 4], default=[1, 2, 4])
    p.add_argument("--mode", choices=["check", "scale", "both"], default="both")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--windows", type=int, default=7)
    p.add_argument("--nve-steps", type=int, default=5)
    p.add_argument("--temperature", type=float, default=50.)
    p.add_argument("--timestep", type=float, default=.00025)
    p.add_argument("--skin", type=float, default=.3)
    p.add_argument("--atol", type=float, default=1e-4, help="Step 0 tolerance in eV or eV/A (globals per atom)")
    p.add_argument("--trajectory-atol", type=float, default=1e-3, help="Subsequent steps, same units")
    p.add_argument("--position-atol", type=float, default=1e-6, help="Step 0 in A, multiplied by 10 for trajectory")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--confirm-cluster-job", action="store_true", help="Run inside the allocated cluster job")
    action.add_argument("--summarize", type=Path, help="Read logs from a generated plan, without launching jobs")
    args = p.parse_args(argv)
    if args.summarize:
        result = summarize(args.summarize)
    else:
        if not all((args.model, args.data, args.out, args.command)):
            p.error("--model, --data, --out and --command are required")
        jobs = prepare(args)
        if not args.confirm_cluster_job:
            print(f"Dry run: wrote {len(jobs)} inputs and plan.json under {args.out}")
            return 0
        for folder, command in jobs:
            print(f"Running {folder}", flush=True)
            with (folder / "stdout.log").open("x") as stream:
                subprocess.run(command, cwd=folder, stdout=stream, stderr=subprocess.STDOUT,
                               env=dict(os.environ, OMP_NUM_THREADS="1"), check=True)
        result = summarize(Path(args.out))
        with (Path(args.out) / "summary.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
