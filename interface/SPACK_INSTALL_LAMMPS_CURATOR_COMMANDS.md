# Spack build and smoke checks

Follow the [recipe guide](SPACK_INSTALL_LAMMPS_CURATOR.md) first. Use Bash
on the target machine. Set `CURATOR_ROOT`, `SPACK_ROOT`, `SPACK_PACKAGE_DIR`
and `LAMMPS_TARBALL` to absolute paths. Pick a **new** `ENV_DIR` and the
Python interpreter that will run ML-IAP. These site-specific Spack steps
have not been run end to end.

## Check dependencies and rebuild the patch

```bash
set -e
source "$SPACK_ROOT/share/spack/setup-env.sh"
spack repo list
spack info lammps
test -f "$SPACK_PACKAGE_DIR/package.py"
PYTHON_EXE=${PYTHON_EXE:-$(command -v python3)}
"$PYTHON_EXE" - <<'PY'
import sys
from pathlib import Path
import Cython, numpy, torch
torch_dir = Path(torch.__file__).resolve().parent / "share/cmake/Torch"
assert (torch_dir / "TorchConfig.cmake").is_file()
print("Torch_DIR", torch_dir)
print("Python_EXECUTABLE", sys.executable)
PY
bash "$CURATOR_ROOT/interface/spack/rebuild_curator_pytorch_patch.sh" \
  --python-exe "$PYTHON_EXE" --lammps-tarball "$LAMMPS_TARBALL" \
  --spack-package-dir "$SPACK_PACKAGE_DIR"
sha256sum "$SPACK_PACKAGE_DIR/curator_pytorch.patch"
grep -n -A3 'curator_pytorch.patch' "$SPACK_PACKAGE_DIR/package.py"
```

Check the digest and pass the printed paths through your recipe. Set
`LMP_SPEC` to the pinned local LAMMPS spec with the desired variants.
Include Python and ML-IAP for the CPU reference tests below.

## Create and install the environment

```bash
: "${LMP_SPEC:?Set the local LAMMPS spec}"
: "${ENV_DIR:?Set a new environment directory}"
PY_VER=$("$PYTHON_EXE" -c 'import platform; print(platform.python_version())')
PY_PREFIX=$("$PYTHON_EXE" -c 'import sys; print(sys.base_prefix)')
mkdir "$ENV_DIR"
cat > "$ENV_DIR/spack.yaml" <<EOF_ENV
spack:
  packages:
    python:
      buildable: false
      externals:
      - spec: "python@$PY_VER"
        prefix: "$PY_PREFIX"
  specs:
  - "$LMP_SPEC"
EOF_ENV
spack -e "$ENV_DIR" concretize
spack -e "$ENV_DIR" install
spack -e "$ENV_DIR" find -p lammps
spack -e "$ENV_DIR" load lammps
LMP=$(command -v lmp)
echo "$LMP"
"$LMP" -h | grep -Ei 'curator|ml-iap|python|kokkos|plumed|\bmc\b'
```

## Verify model execution

For an installed Curator development environment with a source checkout,
run the CPU suite. It checks raw TorchScript, versioned packages, ML-IAP
fallback, forces, virial and NVE motion. If the embedded Python needs a
separate module search path, set `CURATOR_LAMMPS_PYTHONPATH` for this test.
Set `TEST_PYTHON` if your checkout and pytest use a different interpreter.

```bash
CURATOR_LAMMPS_EXECUTABLE="$LMP" "${TEST_PYTHON:-$PYTHON_EXE}" -m pytest -q \
  "$CURATOR_ROOT/test/mliap/test_lammps_executable.py"
```

On a CUDA host, set `INPUT` to a small `run 0` input for a native model
package. Confirm the log reports `native_cuda`.

```bash
"$LMP" -k on g 1 -sf kk -pk kokkos neigh half newton on -in "$INPUT"
```
