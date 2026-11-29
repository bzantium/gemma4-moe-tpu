#!/usr/bin/env bash
# Start vllm serve detached and wait until it answers.
#   scripts/serve.sh <model> [extra vllm serve flags...]
set -euo pipefail

MODEL="$1"; shift
mkdir -p "$HOME/xla_cache" results
export VLLM_XLA_CACHE_PATH="$HOME/xla_cache"

# The bracket keeps pkill from matching a shell whose command line names the server.
pkill -f "[v]llm serve" || true
sleep 2

nohup "$HOME/venv/bin/vllm" serve "$MODEL" "$@" > results/serve.log 2>&1 &
PID=$!
echo "started pid $PID"

# First start compiles TPU graphs, so allow a long wait.
for _ in $(seq 1 180); do
    if curl -sf http://localhost:8000/health >/dev/null; then
        echo "ready"
        exit 0
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "server exited"; tail -40 results/serve.log; exit 1
    fi
    sleep 10
done
echo "timed out"; tail -40 results/serve.log; exit 1
