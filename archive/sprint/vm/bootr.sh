# Flex v6e-4 (tpu-v6e-4r): A/B for vllm-torchtpu#3878 on current main. Same wheel (vllm 0.33.0, which main pins);
# ~/ab/main and ~/ab/pr hold main's and the PR's src/vllm_torchtpu, put first on PYTHONPATH.
set -x
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
~/.local/bin/uv venv -q --seed -p 3.12 ~/venv && ~/venv/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu aiohttp pytest && ~/venv/bin/pip freeze > ~/freeze.txt
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
for v in main pr; do mkdir -p ~/ab/$v && tar -xzf ~/ab_$v.tgz -C ~/ab/$v; (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/$v/ \;); done
export HF_XET_HIGH_PERFORMANCE=1; for m in RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic google/gemma-4-26B-A4B-it; do ~/venv/bin/hf download $m >/dev/null 2>&1; done
mkdir -p ~/res; echo BOOTR_OK >> ~/res/status
bash ~/qr1.sh
