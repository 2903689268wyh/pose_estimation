#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${HERE}/.." && pwd)"
source "${HERE}/env.sh"
export PYTHONPATH="${WORKSPACE}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export TORCH_EXTENSIONS_DIR="${HERE}/outputs/lighting_stress/torch_extensions"
exec "${SMOOTH220_ENV}/bin/python" "${HERE}/run_lighting_stress_pipeline.py" "$@"
