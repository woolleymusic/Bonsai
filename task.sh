#!/usr/bin/env bash
# Run one task through the model and add it to the viewer's record.
# Usage: ./task.sh specs/<spec>.yaml      (scores only: no cut, no recovery)
set -euo pipefail
SPEC="$1"
cd "$(dirname "$0")"
NAME="$(basename "$SPEC" .yaml)"
[ -f "runs/$NAME/pre/prune_run.npz" ] || python3 -m prune_viz extract --spec "$SPEC" --out "runs/$NAME/pre"
python3 -m prune_viz viewer-bundle --run "runs/$NAME/pre" --out "viewer/task_$NAME.json"
echo "  added task_$NAME.json to the record; pick it under Task or Compare in the viewer"
