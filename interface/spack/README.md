# Rebuild the Curator patch for Spack

Use a Curator checkout or unpacked source distribution and a **clean**
LAMMPS `stable_22Jul2025_update3` tarball matching your recipe. The Python
wheel omits this installer. The helper uses Bash, GNU `diff`, `patch` and
Python with the `tarfile` data extraction filter. We tested Python 3.12.

Set `CURATOR_ROOT` to the directory containing `interface/` and `curator/`,
`LAMMPS_TARBALL` to the archive, and `SPACK_PACKAGE_DIR` to the directory
containing the local LAMMPS `package.py`.

```bash
bash "$CURATOR_ROOT/interface/spack/rebuild_curator_pytorch_patch.sh" \
  --python-exe "${PYTHON_EXE:-python3}" \
  --lammps-tarball "$LAMMPS_TARBALL" \
  --spack-package-dir "$SPACK_PACKAGE_DIR"
```

The [builder](../build_patch.py) runs the [manual installer](../install_lammps.py)
on a temporary copy, generates a `-p1` patch, applies it to a clean copy and
compares every managed file byte for byte. Both single-directory and
rootless archives work. An already patched archive fails before publication.

The default output is `curator_pytorch.patch`. The helper updates the first
matching `patch(..., sha256=...)` declaration with a literal 64-digit lowercase
hex digest. Check the printed SHA256 against your recipe. Add the declaration
yourself if missing. Rebuild whenever [the manifest](../sources.json) or
its inputs change. `--patch-name` selects a different filename.
`--override-root` accepts only paths managed by the installer, relative to
the LAMMPS source root.

Pass `--kokkos-lightweight` to include the optional [Kokkos NPT launch
hints](../../docs/lammps/hhu-build.md#direct-cmake-build). The manual
installer accepts the same switch.

See the [recipe guide](../SPACK_INSTALL_LAMMPS_CURATOR.md) and
[command sequence](../SPACK_INSTALL_LAMMPS_CURATOR_COMMANDS.md).
