#!/usr/bin/env python3
"""Install Curator into a LAMMPS stable_22Jul2025_update3 source tree."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


def _configure(text: str) -> str:
    if "set(CURATOR_SOURCES" in text:
        raise ValueError("Use a fresh LAMMPS tree without the legacy Curator patch.")
    # Bypass the top-level source/style glob in PJRT-only builds, including
    # when this tree also holds the traditional Torch-based pair styles.
    packages = "set(STANDARD_PACKAGES\n"
    loop = "foreach(PKG ${STANDARD_PACKAGES})\n"
    styles = "GenerateStyleHeaders(${LAMMPS_STYLE_HEADERS_DIR})"
    for anchor, replacement in (
        (packages, packages + "  CURATOR\n"),
        (loop, loop + '  if(PKG STREQUAL "CURATOR" AND CURATOR_PJRT_ONLY)\n    continue()\n  endif()\n'),
        (styles, "include(Packages/Curator)\n" + styles),
    ):
        if text.count(anchor) != 1:
            raise ValueError("Unsupported LAMMPS CMake package layout.")
        if replacement not in text:
            text = text.replace(anchor, replacement)
    return text


def _prepare_patch(patch: Path, target: Path) -> tuple[list[str], list[str]]:
    """Allow a pristine or already-patched tree, reject a partial patch."""
    text = patch.read_text()
    old = re.findall(r"^--- a/(src/[^\s]+)", text, re.MULTILINE)
    paths = re.findall(r"^\+\+\+ b/(src/[^\s]+)", text, re.MULTILINE)
    if not paths or old != paths or any(
        ".." in Path(p).parts or not (target / p).resolve().is_relative_to(target) for p in paths
    ):
        raise ValueError(f"Invalid source paths in {patch}")
    cmd = ["patch", "-p1", "--force", "--fuzz=0", "--no-backup-if-mismatch", "-i", str(patch)]
    # Check the reverse first. An insert-only hunk can still match a second time.
    if subprocess.run([*cmd, "--dry-run", "--reverse"], cwd=target, capture_output=True).returncode:
        forward = subprocess.run([*cmd, "--dry-run"], cwd=target, capture_output=True, text=True)
        if forward.returncode:
            raise ValueError(f"{patch} does not match this LAMMPS tree.\n{forward.stdout}{forward.stderr}")
        return paths, cmd
    return paths, []


def install(
    root: Path, target: Path, symlink: bool = False, *, kokkos_lightweight: bool = False, pjrt_only: bool = False,
) -> list[str]:
    if pjrt_only and kokkos_lightweight:
        raise ValueError("PJRT-only installations cannot apply Kokkos launch hints.")
    root, target = root.resolve(), target.resolve()
    cmake = target / "cmake/CMakeLists.txt"
    if not cmake.is_file() or not (target / "src/pair.h").is_file():
        raise ValueError("Target is not a LAMMPS source tree.")
    version = (target / "src/version.h").read_text()
    if '#define LAMMPS_VERSION "22 Jul 2025"' not in version or '#define LAMMPS_UPDATE "Update 3"' not in version:
        raise ValueError("Curator requires LAMMPS stable_22Jul2025_update3.")
    if not cmake.resolve().is_relative_to(target):
        raise ValueError("CMakeLists.txt must be inside the LAMMPS tree.")
    configured = _configure(cmake.read_text())

    manifest = json.loads((root / "interface/sources.json").read_text())
    files = manifest["files"]
    if pjrt_only:
        files = [entry for entry in files if entry["module"] in {"build", "distributed", "manifest", "pjrt"}]
    patches = [] if pjrt_only else list(manifest["patches"])
    if kokkos_lightweight:
        patches.append(manifest["optional_patches"]["kokkos_lightweight"])
    sources = [entry["source"] for entry in files] + patches
    missing = [source for source in sources if not (root / source).is_file()]
    if missing:
        raise FileNotFoundError("Missing Curator sources: " + ", ".join(missing))
    for entry in files:
        dest = target / entry["destination"]
        if not dest.parent.resolve().is_relative_to(target):
            raise ValueError(f"Destination outside the LAMMPS tree: {dest}")

    installed = ["cmake/CMakeLists.txt"]
    # Several independent bridges touch different parts of the same source.
    # Apply them together in a scratch tree first so overlapping hunks or a
    # partially patched checkout cannot leave a half-installed LAMMPS tree.
    prepared = [_prepare_patch(root / patch, target) for patch in patches]
    paths = dict.fromkeys(name for names, _ in prepared for name in names)
    if any(command for _, command in prepared):
        with TemporaryDirectory(prefix="curator-patch-") as tmp:
            staged = Path(tmp)
            for name in paths:
                (staged / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target / name, staged / name)
            for _, command in prepared:
                if command:
                    subprocess.run(command, cwd=staged, check=True)
            # Even a clean forward application can invalidate an earlier
            # hunk through patch's line-offset matching.
            for patch in patches:
                if _prepare_patch(root / patch, staged)[1]:
                    raise ValueError(f"Overlapping Curator patches invalidate {patch}")
            for name in paths:
                if (target / name).read_bytes() != (staged / name).read_bytes():
                    shutil.copyfile(staged / name, target / name)
    installed.extend(paths)
    for entry in files:
        source, dest = root / entry["source"], target / entry["destination"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or (symlink and dest.is_file()):
            dest.unlink()
        if symlink:
            dest.symlink_to(source)
        elif not dest.is_file() or source.read_bytes() != dest.read_bytes():
            # A source archive can predate the compiled objects. Give changed
            # files a fresh mtime so Ninja sees upgrades, and leave unchanged
            # files alone to preserve incremental builds.
            shutil.copy(source, dest)
        installed.append(entry["destination"])
    if configured != cmake.read_text():
        cmake.write_text(configured)
    return installed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lammps_source", type=Path)
    parser.add_argument("--curator-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("-e", "--symlink", action="store_true", help="Link Curator sources instead of copying them")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kokkos-lightweight", action="store_true", help="Opt in to Kokkos NPT launch hints")
    mode.add_argument("--pjrt-only", action="store_true", help="Install curator/pjrt without ML-IAP or Kokkos patches")
    args = parser.parse_args()
    installed = install(
        args.curator_root, args.lammps_source, args.symlink,
        kokkos_lightweight=args.kokkos_lightweight, pjrt_only=args.pjrt_only,
    )
    flags = "-DPKG_CURATOR=ON" + (" -DCURATOR_PJRT_ONLY=ON" if args.pjrt_only else "")
    print(f"Installed {len(installed)} source and build files. Configure with {flags}.")
