#!/usr/bin/env python3
"""Generate and verify the Spack patch using the manual LAMMPS installer."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

if __package__:
    from .install_lammps import install
else:
    # The Spack helper also runs as a standalone script with Python -P.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from install_lammps import install


def _generate_patch(
    tarball: Path, root: Path, overrides: Path | None, *, kokkos_lightweight: bool = False, pjrt_only: bool = False,
) -> bytes:
    with tempfile.TemporaryDirectory(prefix="curator-lammps-") as tmp:
        work = Path(tmp)
        base_dir = work / "upstream"
        base_dir.mkdir()
        with tarfile.open(tarball) as archive:
            archive.extractall(base_dir, filter="data")
        trees = [p for p in (base_dir, *base_dir.iterdir()) if (p / "src/pair.h").is_file()]
        if len(trees) != 1:
            raise ValueError("Expected one LAMMPS source tree in the tarball.")
        base = trees[0]
        if (base / "src/CURATOR").exists() or (base / "cmake/Modules/Packages/Curator.cmake").exists():
            raise ValueError("The Spack patch requires a clean upstream tarball without Curator.")
        modified = work / "modified"
        shutil.copytree(base, modified, symlinks=True)
        targets = set(install(root, modified, kokkos_lightweight=kokkos_lightweight, pjrt_only=pjrt_only))
        if overrides is not None:
            if not overrides.is_dir():
                raise FileNotFoundError(overrides)
            for source in overrides.rglob("*"):
                if source.is_file():
                    name = str(source.relative_to(overrides))
                    if name not in targets:
                        raise ValueError(f"Override outside the Curator installation: {name}")
                    shutil.copy2(source, modified / name)

        chunks = []
        for name in sorted(targets):
            old = base / name
            # diff understands missing final newlines and preserves source bytes.
            old_label, old_path = ("a/" + name, str(old)) if old.is_file() else ("/dev/null", "/dev/null")
            result = subprocess.run(
                ["diff", "-u", "--label", old_label, "--label", "b/" + name, old_path, str(modified / name)],
                stdout=subprocess.PIPE,
            )
            if result.returncode not in (0, 1):
                result.check_returncode()
            chunks.append(result.stdout)
        patch = b"".join(chunks)
        if not patch:
            raise ValueError("Refusing to replace a Spack patch with an empty diff.")
        # Check the Spack result against the manual install on a clean tree.
        cmd = ["patch", "--batch", "--forward", "--fuzz=0", "-p1"]
        subprocess.run(cmd, cwd=base, input=patch, check=True, stdout=subprocess.DEVNULL)
        for name in targets:
            if (base / name).read_bytes() != (modified / name).read_bytes():
                raise ValueError(f"Spack patch differs from installed source: {name}")
        return patch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lammps-tarball", type=Path, required=True)
    parser.add_argument("--spack-package-dir", type=Path, required=True)
    parser.add_argument("--curator-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--patch-name", help="Output filename, defaults to curator_pytorch.patch or curator_pjrt.patch")
    parser.add_argument("--override-root", type=Path, help="Optional overrides for files managed by the installer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kokkos-lightweight", action="store_true", help="Opt in to Kokkos NPT launch hints")
    mode.add_argument("--pjrt-only", action="store_true", help="Generate a standalone curator/pjrt patch")
    args = parser.parse_args()
    if args.patch_name is None:
        args.patch_name = "curator_pjrt.patch" if args.pjrt_only else "curator_pytorch.patch"
    if not args.patch_name or args.patch_name in ("..", "package.py") or Path(args.patch_name).name != args.patch_name:
        parser.error("--patch-name must be a filename distinct from package.py")

    data = _generate_patch(
        args.lammps_tarball, args.curator_root, args.override_root,
        kokkos_lightweight=args.kokkos_lightweight, pjrt_only=args.pjrt_only,
    )
    args.spack_package_dir.mkdir(parents=True, exist_ok=True)
    patch = args.spack_package_dir / args.patch_name
    patch.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    recipe = args.spack_package_dir / "package.py"
    if recipe.is_file():
        pattern = re.compile(
            r'''(patch\(\s*["']''' + re.escape(args.patch_name)
            + r'''["']\s*,\s*sha256\s*=\s*["'])[0-9a-f]{64}(["'])'''
        )
        updated, count = pattern.subn(lambda m: m[1] + digest + m[2], recipe.read_text(), count=1)
        if count:
            recipe.write_text(updated)
        else:
            print(f"No matching patch hash in {recipe}.")
    print(f"Verified patch {patch}\nSHA256 {digest}")


if __name__ == "__main__":
    main()
