#!/bin/bash
# run1.sh NAME [serve flags]: v6e-1 MTP debugging run. Serves the FP8 target with a small
# context, sends the greedy probe, saves spec-decode metrics, then sweeps concurrency 1/4/8.
N=$1; shift; R=~/res; mkdir -p $R; M=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
rm -rf ~/.cache/vllm /tmp/* 2>/dev/null; export VLLM_DISABLE_COMPILE_CACHE=1
pkill -f "[v]llm serve"; sleep 5; T0=$(date +%s)
~/venv/bin/vllm serve $M --kv-cache-dtype fp8 --no-enable-prefix-caching --max-model-len 2048 --max-num-seqs 8 --gpu-memory-utilization ${GMU:-0.95} --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' "$@" > $R/$N.serve.log 2>&1 &
P=$!
until curl -sf localhost:8000/health >/dev/null; do kill -0 $P 2>/dev/null || { echo "$N FAIL_START" >> $R/status; exit 1; }; sleep 15; done
echo "$N startup_s $(( $(date +%s) - T0 ))" >> $R/status
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' -d @$HOME/p.json > $R/$N.probe.json
curl -s localhost:8000/metrics | grep -E "^vllm:spec_decode" > $R/$N.metrics.probe
for c in 1 4 8; do timeout 1500 ~/venv/bin/vllm bench serve --model $M --dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos \
  --num-prompts $(( c*8 > 16 ? c*8 : 16 )) --max-concurrency $c --save-result --result-dir $R --result-filename $N.c$c.json > $R/$N.c$c.log 2>&1; done
curl -s localhost:8000/metrics | grep -E "^vllm:spec_decode" > $R/$N.metrics
echo "$N done" >> $R/status; kill $P; sleep 15
