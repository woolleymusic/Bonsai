#!/usr/bin/env bash
# Full round trip for one task_spec. Usage: ./roundtrip.sh specs/<spec>.yaml runs/<name> [tau]
set -euo pipefail
SPEC="$1"
R="$2"
TAU="${3:-0.41}"
cd "$(dirname "$0")"
[ -f "$R/pre/prune_run.npz" ] || python3 -m prune_viz extract --spec "$SPEC" --out "$R/pre"
python3 -m prune_viz eval --spec "$SPEC" | tee "$R/eval_original.json"
python3 -m prune_viz keep-mask --run "$R/pre" --spec "$SPEC" --tau "$TAU" --out "$R/keep_mask.json"
python3 -m prune_viz prune --spec "$SPEC" --run "$R/pre" --keep-mask "$R/keep_mask.json" --out "$R/pruned"
python3 -m prune_viz eval --spec "$SPEC" --model-path "$R/pruned/model" | tee "$R/eval_pruned.json"
python3 -m prune_viz recover --spec "$SPEC" --model "$R/pruned/model" --out "$R/recovered"
python3 -m prune_viz extract --spec "$SPEC" --stage post_ft --parent "$R/pre" \
  --channel-map "$R/pruned/parent_channel_map.json" --model-path "$R/recovered/model" \
  --keep-mask-ref "$R/keep_mask.json" --out "$R/post"
python3 -m prune_viz overlay --pre "$R/pre" --post "$R/post" --out "$R/overlay"
python3 -m prune_viz viewer-bundle --run "$R/pre" --overlay "$R/overlay" --out "$R/viewer_bundle.json"
