#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash render_all_cases.sh PACKED_SOURCE.blend OUTPUT_ROOT [renderer options]" >&2
  exit 2
fi

bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
blend="$1"
output="$2"
shift 2

for case_id in smooth220 full360 free_drift two_impulse approach_flyaround; do
  "${BLENDER_BIN:-blender}" -b "$blend" --disable-autoexec --python-exit-code 1 \
    --python "$bundle_dir/scripts/render_cw_dataset.py" -- \
    --config "$bundle_dir/cases.json" --case "$case_id" --output-dir "$output/$case_id" "$@"
done
