#!/bin/bash
# Open the raw XProf traces in the XProf web UI.
# Every *.xplane.pb under results/prof/ (gitignored) is linked into one logdir as its own run,
# named after its path, so all runs show up in the run picker.
#   analysis/xprof/view.sh [PORT]     (default 8791), then open http://localhost:PORT
# First time: python3 -m venv .venv-xprof && .venv-xprof/bin/pip install xprof==2.24.3
set -e
cd "$(dirname "$0")/../.."
V=results/prof/_view/plugins/profile; rm -rf results/prof/_view; mkdir -p $V
find results/prof -name "*.xplane.pb" -not -path "*/_view/*" | while read f; do
  run=$(dirname "${f#results/prof/}" | tr '/' '_'); mkdir -p "$V/$run"; ln -sf "$PWD/$f" "$V/$run/$(basename "$f")"
done
echo "$(ls $V | wc -l | tr -d ' ') runs linked"
exec .venv-xprof/bin/xprof --logdir results/prof/_view --port "${1:-8791}"
