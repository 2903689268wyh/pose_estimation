#!/usr/bin/env bash
# Track the first 20 smooth220 frames and write ER / ET / EP.
# Usage, from anywhere:
#   bash smooth220_repro/run_smoke20.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${HERE}/.." && pwd)"
# shellcheck disable=SC1091
source "${HERE}/env.sh"
export PYTHONPATH="${WORKSPACE}${PYTHONPATH:+:${PYTHONPATH}}"
exec micromamba run -p "${SMOOTH220_ENV}" python -m smooth220_repro.run_smoke20 "$@"
