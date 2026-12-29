#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg

for script in scripts/step[0-9][0-9]_*.py; do
    printf '\nRunning %s\n' "$script"
    "${PYTHON:-python3}" -u "$script"
done
