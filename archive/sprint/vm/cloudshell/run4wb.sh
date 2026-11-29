#!/bin/bash
# run.sh NAME [serve flags]: start vllm serve, sweep concurrency with vllm bench serve
N=$1; shift; R=~/res; mkdir -p $R; M=google/gemma-4-26B-A4B-it
# The hub cache keeps blobs outside models--*/ here, so `rm -rf models--X` leaves X's weights on disk. Drop blobs no snapshot
# links to, then make sure $M is complete (a partial snapshot otherwise loads as a 1-shard model).
python3 -c "import os,glob;h=os.path.expanduser('~/.cache/huggingface/hub');k={os.path.realpath(l) for l in glob.glob(h+'/models--*/snapshots/**',recursive=True) if os.path.islink(l)};[os.remove(b) for b in glob.glob(h+'/blobs/*')+glob.glob(h+'/models--*/blobs/*') if os.path.realpath(b) not in k]"
HF_XET_HIGH_PERFORMANCE=1 ~/venv/bin/hf download $M >/dev/null 2>&1 || { echo "$N DL_FAIL" >> ~/res/status; exit 1; }
rm -rf ~/.cache/vllm /tmp/* 2>/dev/null; export VLLM_DISABLE_COMPILE_CACHE=1
pkill -f "[v]llm serve"; pkill -f "[V]LLM::"; for i in $(seq 24); do sudo lsof /dev/vfio/* >/dev/null 2>&1 || break; sleep 5; done; pkill -9 -f "[V]LLM::"; sleep 5; T0=$(date +%s)
~/venv/bin/vllm serve $M --kv-cache-dtype fp8 --no-enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.8 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' "$@" > $R/$N.serve.log 2>&1 &
P=$!
until curl -sf localhost:8000/health >/dev/null; do kill -0 $P 2>/dev/null || { echo "$N FAIL_START" >> $R/status; exit 1; }; sleep 15; done
echo "$N startup_s $(( $(date +%s) - T0 ))" >> $R/status
for c in 1 8 32 64 1 8 32 64; do n=$(( c*4 > 64 ? c*4 : 64 )); timeout 1500 ~/venv/bin/vllm bench serve --model $M --dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos \
  --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.c$c.json > $R/$N.c$c.log 2>&1; done
echo "$N done" >> $R/status; kill $P; sleep 15; pkill -f "[V]LLM::"
