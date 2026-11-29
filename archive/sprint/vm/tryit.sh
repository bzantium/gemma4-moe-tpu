# The blog's "Try it yourself" block, verbatim except: the companion repo is copied in (~/gemma4-moe-tpu, not cloned while
# it is private), the venv is ~/tv, and a ShareGPT sweep is added after the random one. Results: ~/res/tryit/.
set -x; R=~/res/tryit; mkdir -p $R; cd ~
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10; rm -rf ~/.cache/vllm /tmp/* 2>/dev/null
~/.local/bin/uv venv --seed -p 3.12 ~/tv && source ~/tv/bin/activate
pip install -q --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu
bash gemma4-moe-tpu/scripts/vm/patch_mtp_head.sh
python gemma4-moe-tpu/scripts/vm/patch_int8_ckpt.py
python gemma4-moe-tpu/scripts/kernels/rpa_decode_blocks_patch.py \
  $(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')  # adds TPU_RPA_DECODE_BLOCKS
M=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor
hf download $M --exclude=model.safetensors
T0=$(date +%s)
USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 \
TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128 TPU_RPA_DECODE_BLOCKS=8192,512 \
vllm serve $M \
  --tensor-parallel-size 4 --enable-expert-parallel \
  --kv-cache-dtype fp8 --max-model-len 8192 --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' > $R/serve.log 2>&1 &
P=$!; until curl -sf localhost:8000/health >/dev/null; do kill -0 $P 2>/dev/null || { echo "tryit FAIL_START" >> ~/res/status; exit 1; }; sleep 15; done
echo "tryit startup_s $(( $(date +%s) - T0 ))" >> ~/res/status
cd $R
for pass in 1 2; do for c in 1 8 32 64; do
  vllm bench serve --model $M \
    --dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos \
    --num-prompts $(( c*4 > 64 ? c*4 : 64 )) --max-concurrency $c \
    --save-result --result-filename c$c.json > r256.p$pass.c$c.log 2>&1
done; done
for pass in 1 2; do for c in 1 8 32 64; do
  vllm bench serve --model $M --dataset-name sharegpt --dataset-path ~/data/ShareGPT_V3_unfiltered_cleaned_split.json \
    --num-prompts $(( c*4 > 64 ? c*4 : 64 )) --max-concurrency $c --save-result --result-filename sg.c$c.json > sg.p$pass.c$c.log 2>&1
done; done
python ~/gsm8k.py --model $M --out $R/gsm.json > $R/gsm.log 2>&1; echo "tryit gsm $(tail -1 $R/gsm.log)" >> ~/res/status
deactivate; kill $P; sleep 15; pkill -f "[V]LLM::"; echo "tryit done" >> ~/res/status
