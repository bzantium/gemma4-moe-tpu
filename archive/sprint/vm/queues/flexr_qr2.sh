# Flex r after qr1: MTP k=3 on main and on the PR, to run the drafter's capped KV block path (_cap_kv_block)
# end to end. Both trees get the #3864 drafter head fix so drafts are accepted. Marker: QR2DONE.
until grep -q QR1DONE ~/res/status; do sleep 30; done
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
for v in main pr; do sed -i 's/any(key in name for key in shared_keys)$/any(key in name for key in shared_keys if key != "embed_tokens")/' ~/ab/$v/vllm_torchtpu/spec_decode/eagle3.py; done
G=$SP/vllm/model_executor/models/gemma4_mtp.py; grep -q '"model.embed_tokens.": "lm_head."' $G || sed -i 's/"pre_projection.": "model.pre_projection.",/&\n            "model.embed_tokens.": "lm_head.",/' $G
~/venv/bin/hf download google/gemma-4-26B-A4B-it-assistant >/dev/null 2>&1
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
SPC='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" r256 ab-$v-i8-mtp3 $EP --gpu-memory-utilization 0.6 --speculative-config "$SPC"; done
echo QR2DONE >> ~/res/status
