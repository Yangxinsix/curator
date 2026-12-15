"""Check the rendered LAMMPS input and launch options for a model package."""
from __future__ import annotations

import re
import shlex
from pathlib import Path

from ...lammps_package import validate_capabilities


def _commands(script: str) -> dict[str, list[list[str]]]:
    commands = {}
    pending = []
    for line in script.splitlines():
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        pending.extend(fields)
        if pending[-1] == "&":
            pending.pop()
            continue
        commands.setdefault(pending[0], []).append(pending[1:])
        pending = []
    if pending:
        raise ValueError("Unfinished LAMMPS input continuation.")
    return commands


def _validate_kokkos_options(args: list[str], *, mpi_backend: str | None = None) -> list[str]:
    # The accelerated executor asks for its own full list. Kokkos must still
    # use global half storage to allow Newton pair on.
    required = [("neigh", "half"), ("newton", "on")]
    if mpi_backend == "mliap":
        # Classic atom and feature exchanges work on both CUDA and Kokkos
        # Serial. The latter ignores gpu/aware and needs comm no explicitly.
        required.append(("comm", "no"))
    missing = []
    for key, expected in required:
        if key not in args:
            missing.extend([key, expected])
            continue
        i = args.index(key)
        if args.count(key) != 1 or args[i + 1:i + 2] != [expected]:
            raise ValueError(f"Curator requires Kokkos {key} {expected}.")
    if mpi_backend == "mliap":
        for i, key in enumerate(args):
            if key.startswith("comm/") and args[i + 1:i + 2] != ["no"]:
                raise ValueError("Curator ML-IAP MPI requires classic communication (comm no).")
    if mpi_backend in {"native_cuda", "mliap"}:
        aware = [i for i, arg in enumerate(args) if arg in ("gpu/aware", "cuda/aware")]
        if not aware:
            missing.extend(["gpu/aware", "off"])
        elif len(aware) != 1 or args[aware[0] + 1:aware[0] + 2] not in (["off"], ["no"], ["false"], ["0"]):
            raise ValueError("Curator multi-GPU execution requires Kokkos gpu/aware off.")
    if mpi_backend == "native_cuda":
        # gpu/aware off already changes native CUDA's device communication
        # to the classic path. An explicit "comm host" takes a different path.
        for i, key in enumerate(args):
            if key in ("comm", "comm/exchange", "comm/forward", "comm/reverse") and args[i + 1:i + 2] == ["host"]:
                raise ValueError("Native multi-GPU Curator requires classic communication (comm no).")
    return missing


def validate_package_input(
    script: str, *, manifest: dict, model_file: Path, run_dir: Path, steps: int, mpi_ranks: int = 1,
) -> tuple[str, bool]:
    """Check actual commands after placeholder substitution, including custom inputs."""
    commands = _commands(script)
    if commands.get("units") != [["metal"]]:
        raise ValueError("Curator model packages require units metal.")
    if any(args[:1] != ["on"] for args in commands.get("newton", [])):
        raise ValueError("Curator model packages require newton on.")

    styles = commands.get("pair_style", [])
    pjrt = manifest["backend"] == "pjrt"
    if len(styles) != 1 or not styles[0]:
        expected = "curator/pjrt" if pjrt else "curator"
        raise ValueError(f"A model package requires exactly one pair_style {expected}.")
    style = styles[0]
    hybrid = style[0] in {"hybrid", "hybrid/overlay"}
    candidates = style[1:] if hybrid else style[:1]
    selected = [name for name in candidates if name in {"curator", "curator/kk", "curator/pjrt"}]
    if pjrt:
        if selected != ["curator/pjrt"]:
            raise ValueError("A PJRT model package requires pair_style curator/pjrt.")
    elif len(selected) != 1 or selected[0] == "curator/pjrt":
        raise ValueError("Curator model packages require pair_style curator (optionally /kk).")
    coeffs = commands.get("pair_coeff", [])
    if hybrid:
        coeffs = [args[:2] + args[3:] for args in coeffs if args[2:3] == selected]
    if len(coeffs) != 1 or len(coeffs[0]) < 3 or coeffs[0][:2] != ["*", "*"]:
        raise ValueError("Expected a single pair_coeff * * for the Curator model package.")
    if (run_dir / coeffs[0][2]).resolve() != model_file.resolve():
        raise ValueError("pair_coeff must reference the selected model.json via {model_file}.")
    required = {"energy", "forces"}
    for args in commands.get("compute", []):
        if len(args) < 3:
            continue
        style = args[2].removesuffix("/kk")
        # Keep kinetic-only and non-pair computes independent of the pair style.
        if style == "pe/atom" and (len(args) == 3 or "pair" in args[3:]):
            required.add("atomic_energy")
        if style in {"pressure", "stress/atom", "centroid/stress/atom"} and (
            len(args) == 4 or {"pair", "virial"}.intersection(args[4:])
        ):
            if style == "centroid/stress/atom":
                raise ValueError("Curator does not provide centroid/stress/atom.")
            required.add("virial" if style == "pressure" else "atomic_virial")
    capabilities = manifest["capabilities"]
    if not capabilities.get("production_md", True):
        if steps or "minimize" in commands or any(args[:1] != ["0"] for args in commands.get("run", [])):
            raise ValueError("Diagnostic Curator models support only run 0.")
    atom_style = commands.get("atom_style", [["atomic"]])[-1]
    if pjrt and atom_style != ["atomic"]:
        raise ValueError("Curator PJRT requires atom_style atomic.")
    if atom_style not in (["atomic"], ["charge"], ["full"]):
        raise ValueError("Curator model packages require atom_style atomic, charge or full.")
    kokkos = selected[0] == "curator/kk"
    for args in commands.get("package", []):
        if args[:1] == ["kokkos"]:
            if pjrt:
                raise ValueError("Curator PJRT does not support Kokkos. Remove package kokkos.")
            # A package command in the input runs after the launcher's -pk.
            # Check ML-IAP overrides without requiring the script to repeat -pk.
            halo = mpi_ranks > 1 and manifest["backend"] == "mliap"
            missing = _validate_kokkos_options(args[1:], mpi_backend="mliap" if halo else None)
            if "neigh" in missing or "newton" in missing:
                raise ValueError("An explicit package kokkos command must set neigh half newton on.")
            kokkos = True
    for args in commands.get("suffix", []):
        if pjrt:
            if len(args) != 1 or args[0] not in {"off", "no", "false"}:
                raise ValueError("Curator PJRT requires suffix off and does not support Kokkos.")
            continue
        if args != ["kk"]:
            raise ValueError("Only suffix kk is supported in a Curator model package script.")
        kokkos = True
    # The launcher may still enable Kokkos when the script does not mention it.
    validate_capabilities(manifest, species=coeffs[0][3:], required_outputs=required,
                          kokkos=True if kokkos else None)
    return atom_style[0], kokkos


def mpi_rank_count(command: list[str]) -> int:
    for i, token in enumerate(command):
        match = re.fullmatch(r"(?:--?np?|--ntasks)=?(\d*)", token)
        if match:
            value = match[1] or (command[i + 1] if i + 1 < len(command) else "")
            if not value.isdecimal():
                raise ValueError(f"Expected an MPI rank count after {token}.")
            return int(value)
    return 1


def package_command(command: list[str], manifest: dict, kokkos_requested: bool) -> list[str]:
    """Preserve launchers and user tuning, filling in missing Kokkos settings once."""
    if not command or any(flag in command for flag in ("-in", "-i")):
        raise ValueError("Specify a LAMMPS executable without -in. The engine supplies the input file.")
    flags = {}
    for i, flag in enumerate(command):
        if flag in ("-k", "-kokkos"):
            key = "kokkos"
        elif flag in ("-sf", "-suffix"):
            key = "suffix"
        elif flag in ("-pk", "-package") and command[i + 1:i + 2] == ["kokkos"]:
            key = "package"
        else:
            continue
        end = i + 1
        while end < len(command) and not command[end].startswith("-"):
            end += 1
        if key in flags or end == i + 1:
            raise ValueError(f"Duplicate or incomplete LAMMPS option {flag}.")
        flags[key] = (end, command[i + 1:end])

    k_end, k_args = flags.get("kokkos", (0, []))
    _, suffix = flags.get("suffix", (0, []))
    pk_end, pk_args = flags.get("package", (0, []))
    enabled = bool(k_args) and k_args[0] in {"on", "yes", "true"}
    kokkos = kokkos_requested or enabled or "kk" in suffix or bool(pk_args)
    ranks = mpi_rank_count(command)
    validate_capabilities(
        manifest, mpi_ranks=ranks, kokkos=kokkos,
        use_fallback=manifest["backend"] == "native_cuda" and not kokkos,
    )
    if not kokkos:
        return command
    if (k_args and not enabled) or (suffix and suffix != ["kk"]):
        raise ValueError("Conflicting Kokkos options. Curator requires -k on and -sf kk.")

    mpi_backend = manifest["backend"] if ranks > 1 else None
    # All devices visible per rank is the default. A launcher that masks to
    # one device per rank can explicitly pass "-k on g 1".
    gpus = str(ranks) if mpi_backend in {"native_cuda", "mliap"} else "1"
    result = list(command)
    additions = []
    if not k_args:
        result.extend(["-k", "on", "g", gpus])
    else:
        gpu_options = [i for i, arg in enumerate(k_args) if arg in ("g", "gpus")]
        if not gpu_options:
            # Explicit threads without a GPU count select host Kokkos for ML-IAP.
            if manifest["backend"] != "mliap" or not {"t", "threads"}.intersection(k_args):
                additions.append((k_end, ["g", gpus]))
        else:
            i = gpu_options[0] + 1
            if len(gpu_options) > 1 or i >= len(k_args) or not k_args[i].isdecimal() or int(k_args[i]) < 1:
                raise ValueError("Expected one positive Kokkos GPU count after g.")
    if not suffix:
        result.extend(["-sf", "kk"])
    missing = _validate_kokkos_options(pk_args, mpi_backend=mpi_backend)
    if pk_args:
        additions.append((pk_end, missing))
    else:
        result.extend(["-pk", "kokkos", *missing])
    for end, args in sorted(additions, reverse=True):
        result[end:end] = args
    return result
