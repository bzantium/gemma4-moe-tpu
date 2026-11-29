# Flex v6e-4 (tpu-v6e-4i): install, private package copies with the kernel patches, checkpoints, then the profile queue.
set -x
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
~/.local/bin/uv venv -q --seed -p 3.12 ~/venv && ~/venv/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu aiohttp pytest && ~/venv/bin/pip freeze > ~/freeze.txt
# Drafter LM head fix (#3864, minimal form); without it the drafter's drafts are all rejected.
source ~/venv/bin/activate && bash ~/patch_mtp_head.sh
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
mkdir -p ~/kp/pkg && cp -r $SP/vllm_torchtpu ~/kp/pkg/ && ~/venv/bin/python ~/rpa_decode_blocks_patch.py ~/kp/pkg
mkdir -p ~/rt/pkg ~/rt/t && cp -r $SP/vllm_torchtpu ~/rt/pkg/ && (cd ~/rt/pkg && patch -p1 -s < ~/rpa.diff) && cp ~/test_rpa_decode_block_sizes.py ~/rt/t/
rm -rf ~/kp2 && mkdir -p ~/kp2 && cp -r ~/kp/pkg ~/kp2/pkg && python3 ~/static_verify_patch.py ~/kp2/pkg
export HF_XET_HIGH_PERFORMANCE=1; for m in RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic google/gemma-4-26B-A4B-it-assistant; do ~/venv/bin/hf download $m >/dev/null 2>&1; done
mkdir -p ~/res; echo BOOTI_OK >> ~/res/status
bash ~/qi1.sh
