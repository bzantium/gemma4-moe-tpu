# v6e-4 (flex tpu-v6e-4s or spot tpu-v6e-4t; whichever comes up first runs qs1): final-config re-runs on one VM,
# MTP accuracy with a working drafter, a profile with nonzero acceptance, and the blog's "Try it yourself" verbatim.
set -x
[ -f ~/res/status ] && grep -q BOOTS_OK ~/res/status && exec bash ~/qs1.sh
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
~/.local/bin/uv venv -q --seed -p 3.12 ~/venv && ~/venv/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu aiohttp pytest && ~/venv/bin/pip freeze > ~/freeze.txt
source ~/venv/bin/activate && bash ~/gemma4-moe-tpu/scripts/vm/patch_mtp_head.sh; deactivate
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
rm -rf ~/kp && mkdir -p ~/kp/pkg && cp -r $SP/vllm_torchtpu ~/kp/pkg/ && ~/venv/bin/python ~/gemma4-moe-tpu/scripts/kernels/rpa_decode_blocks_patch.py ~/kp/pkg
grep -q 'key != "embed_tokens"' ~/kp/pkg/vllm_torchtpu/spec_decode/eagle3.py && echo KP_MTP_OK
export HF_XET_HIGH_PERFORMANCE=1; for m in RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic google/gemma-4-26B-A4B-it-assistant; do ~/venv/bin/hf download $m >/dev/null 2>&1; done
~/venv/bin/hf download anon8231489123/ShareGPT_Vicuna_unfiltered ShareGPT_V3_unfiltered_cleaned_split.json --repo-type dataset --local-dir ~/data >/dev/null 2>&1
mkdir -p ~/res; echo BOOTS_OK >> ~/res/status
bash ~/qs1.sh
