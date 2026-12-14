#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${HERE}/.." && pwd)"
source "${HERE}/env.sh"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${WORKSPACE}${PYTHONPATH:+:${PYTHONPATH}}"
exec micromamba run -p "${SMOOTH220_ENV}" python "${HERE}/run_exp1_ablation.py" "$@"