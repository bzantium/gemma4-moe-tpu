#!/usr/bin/env bash
# Idempotent VM setup. Safe to rerun after a Spot VM is recreated.
# Pin the plugin with VLLM_TORCHTPU_VERSION=0.32.0; unset installs the latest release.
#   ./scripts/tpu.sh run "VLLM_TORCHTPU_VERSION=0.32.0 bash scripts/setup_vm.sh"
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

VENV="$HOME/venv"
[ -x "$VENV/bin/pip" ] || uv venv --seed --python 3.12 "$VENV"

PKG="vllm-torchtpu${VLLM_TORCHTPU_VERSION:+==$VLLM_TORCHTPU_VERSION}"
"$VENV/bin/pip" install -q --extra-index-url https://download.pytorch.org/whl/cpu "$PKG" aiohttp

"$VENV/bin/python" - <<'EOF'
import importlib.metadata as m
for pkg in ("vllm", "vllm-torchtpu", "torch", "torch-tpu"):
    try:
        print(pkg, m.version(pkg))
    except m.PackageNotFoundError:
        print(pkg, "not installed")
EOF
