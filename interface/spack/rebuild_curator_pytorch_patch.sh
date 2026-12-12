#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_exe="${PYTHON_EXE:-python3}"
args=()
while (( $# )); do
  case "$1" in
    --python-exe) python_exe="${2:?--python-exe requires a Python executable}"; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
exec "$python_exe" "${SCRIPT_DIR}/../build_patch.py" "${args[@]}"
