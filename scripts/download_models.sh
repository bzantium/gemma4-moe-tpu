#!/usr/bin/env bash
# Fetch the project checkpoints. Resumes after an interrupted download.
set -euo pipefail

export HF_XET_HIGH_PERFORMANCE=1
for repo in RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic google/gemma-4-26B-A4B-it-assistant; do
    "$HOME/venv/bin/hf" download "$repo" --exclude "*.gguf" >/dev/null
    echo "done $repo"
done
du -sh "$HOME/.cache/huggingface/hub"/* 2>/dev/null
df -h / | tail -1
