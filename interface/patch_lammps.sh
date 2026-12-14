#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_EXE:-python3}" "${SCRIPT_DIR}/install_lammps.py" "$@"
