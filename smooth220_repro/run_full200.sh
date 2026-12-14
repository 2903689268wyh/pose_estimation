#!/usr/bin/env bash
# Track and reconstruct the first 200 smooth220 frames, then write step images.
# Usage, from anywhere:
#   bash smooth220_repro/run_full200.sh
#   bash smooth220_repro/run_full200.sh --track-only
#   bash smooth220_repro/run_full200.sh --visualize-only --output smooth220_repro/outputs/smoke20
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${HERE}/.." && pwd)"
# shellcheck disable=SC1091
source "${HERE}/env.sh"
export PYTHONPATH="${WORKSPACE}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND=Agg
exec micromamba run -p "${SMOOTH220_ENV}" python -m smooth220_repro.run_full200 "$@"
