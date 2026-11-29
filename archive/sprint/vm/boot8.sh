# Fresh-VM bootstrap after a recreate (Spot preemption or a dead VM): install, fetch the
# checkpoints, then resume queue8.sh, which skips runs already marked done in ~/res/status.
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
~/.local/bin/uv venv -q --seed -p 3.12 ~/venv && ~/venv/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu aiohttp && ~/venv/bin/pip freeze > ~/freeze.txt
export HF_XET_HIGH_PERFORMANCE=1; for m in RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic google/gemma-4-26B-A4B-it-assistant; do ~/venv/bin/hf download $m >/dev/null 2>&1; done
echo BOOT_OK; bash ~/queue8.sh
