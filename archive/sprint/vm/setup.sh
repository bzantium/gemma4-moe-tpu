#!/bin/bash
# One-shot VM setup used for the v6e-4 session (latest vllm-torchtpu, unpinned).
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv -q --seed -p 3.12 ~/venv && ~/venv/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu aiohttp && ~/venv/bin/pip freeze > ~/freeze.txt && echo PIP_OK
