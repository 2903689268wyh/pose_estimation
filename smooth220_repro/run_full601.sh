#!/usr/bin/env bash
# Run sensor-reference-frame tracking on frames 0..600, then evaluate and visualize.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${HERE}/.." && pwd)"
source "${HERE}/env.sh"
export PYTHONPATH="${WORKSPACE}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND=Agg
if [[ "$#" -gt 0 && "$1" == "--output" ]]; then
  OUT_DIR="$2"; shift 2
else
  BASE="${HERE}/outputs/full601"
  OUT_DIR="$BASE"
  if [[ -e "$BASE" && -n "$(ls -A "$BASE" 2>/dev/null || true)" ]]; then OUT_DIR="${BASE}_$(date +%Y%m%d_%H%M%S)"; fi
fi
exec micromamba run -p "${SMOOTH220_ENV}" python -m smooth220_repro.run_full601 --output "$OUT_DIR" "$@"
