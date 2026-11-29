#!/bin/bash
# run4d.sh = run4s.sh plus long-decode presets dec4k (256 in / 4,096 out) and dec8k (256 / 7,680, c<=32), one pass each
# (the server is warmed by an earlier preset; decode kernels do not recompile per KV length), fewer prompts.
# HF_DL_ARGS adds `hf download` flags (e.g. --exclude=model.safetensors). gsm = one GSM8K pass (benchmarks/gsm8k.py at ~/gsm8k.py).
# One server start, then for each preset two passes (second = warm); serve-log line numbers go to status for per-preset acceptance.
N=$1; shift; R=~/res; mkdir -p $R; M=${MODEL:-RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic}; SG=~/data/ShareGPT_V3_unfiltered_cleaned_split.json
# Disk guard (97 GB boot disk; BF16 is ~49 GB, the FP8 and INT8 checkpoints ~27 GB each): with under 60 GB free, drop every
# cached checkpoint except $M and the MTP drafter before downloading, so two big checkpoints never pile up.
F=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9); H=~/.cache/huggingface/hub; K1=models--${M//\//--}
[ "$F" -lt 60 ] && for d in $H/models--*; do case $(basename $d) in $K1|*-assistant) ;; *) rm -rf "$d";; esac; done
# The hub cache keeps blobs outside models--*/ here (in nested blobs/xx/ directories), so `rm -rf models--X` leaves X's weights on disk. Drop blobs no snapshot
# links to, then make sure $M is complete (a partial snapshot otherwise loads as a 1-shard model).
python3 -c "import os,glob;h=os.path.expanduser('~/.cache/huggingface/hub');k={os.path.realpath(l) for l in glob.glob(h+'/models--*/snapshots/**',recursive=True) if os.path.islink(l)};[os.remove(b) for b in glob.glob(h+'/blobs/**',recursive=True)+glob.glob(h+'/models--*/blobs/**',recursive=True) if os.path.isfile(b) and os.path.realpath(b) not in k]"
HF_XET_HIGH_PERFORMANCE=1 ~/venv/bin/hf download $M $HF_DL_ARGS >/dev/null 2>&1 || { echo "$N DL_FAIL" >> ~/res/status; exit 1; }
[ -f $SG ] || ~/venv/bin/hf download anon8231489123/ShareGPT_Vicuna_unfiltered ShareGPT_V3_unfiltered_cleaned_split.json --repo-type dataset --local-dir ~/data >/dev/null 2>&1
# Startup: with FAST_START=1, the four ranks split the precompile buckets and replay each other's artifacts
# (TPU_PARALLEL_PRECOMPILE + TPU_PRECOMPILE_PEER_REPLAY). That needs the compile cache, so each start gets a fresh,
# empty cache root: nothing carries over between runs, as with VLLM_DISABLE_COMPILE_CACHE=1. These knobs do not change
# what is compiled. Without FAST_START: every rank compiles every bucket, compile cache off (as before).
rm -rf ~/.cache/vllm ~/vcache.* /tmp/* 2>/dev/null; pkill -f "[v]llm serve"
if [ "${FAST_START:-0}" = 1 ]; then export VLLM_CACHE_ROOT=$(mktemp -d ~/vcache.XXXX) TPU_PARALLEL_PRECOMPILE=1 TPU_PRECOMPILE_PEER_REPLAY=1 TPU_PRECOMPILE_BIGGEST_FIRST=1
else export VLLM_DISABLE_COMPILE_CACHE=1; fi
# Children rename themselves VLLM::EngineCore / VLLM::Worker_*, survive a parent kill and keep /dev/vfio/* open (next start: FAIL_START).
pkill -f "[V]LLM::"; for i in $(seq 24); do sudo lsof /dev/vfio/* >/dev/null 2>&1 || break; sleep 5; done; pkill -9 -f "[V]LLM::"; sleep 5; T0=$(date +%s)
~/venv/bin/vllm serve $M --kv-cache-dtype fp8 --no-enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.8 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' "$@" > $R/$N.serve.log 2>&1 &
P=$!; until curl -sf localhost:8000/health >/dev/null; do kill -0 $P 2>/dev/null || { echo "$N FAIL_START" >> $R/status; exit 1; }; sleep 15; done
echo "$N startup_s $(( $(date +%s) - T0 ))" >> $R/status
for k in ${K:-r256}; do
if [ $k = prof ]; then  # XProf: warm pass, then one profiled pass each at c=1 and c=64 (serve with --profiler-config)
  B="--dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos"; PD=~/prof/$N; mkdir -p $PD
  for c in 1 64; do ~/venv/bin/vllm bench serve --model $M $B --num-prompts $(( c*2 > 32 ? c*2 : 32 )) --max-concurrency $c > /dev/null 2>&1; done
  for c in 1 64; do ls $PD > $PD/.before; timeout 1800 ~/venv/bin/vllm bench serve --model $M $B --num-prompts $(( c*2 > 16 ? c*2 : 16 )) --max-concurrency $c --profile > $R/$N.prof.c$c.log 2>&1
    mkdir -p $PD/c$c; for f in $(ls $PD | grep -vxF -f $PD/.before | grep -v "^c[0-9]"); do mv $PD/$f $PD/c$c/; done; done
  echo "$N prof $(du -sh $PD | cut -f1)" >> $R/status; continue; fi
if [ $k = gsm ]; then ~/venv/bin/python ~/gsm8k.py --model $M --out $R/$N.gsm.json > $R/$N.gsm.log 2>&1; echo "$N gsm $(tail -1 $R/$N.gsm.log)" >> $R/status; continue; fi
C="1 8 32 64"; case $k in
r256) B="--dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos";;
in4k) B="--dataset-name random --random-input-len 4096 --random-output-len 128 --ignore-eos"; C="1 8 32";;
o1k) B="--dataset-name random --random-input-len 256 --random-output-len 1024 --ignore-eos";;
sg) B="--dataset-name sharegpt --dataset-path $SG";;
lctx) B="--dataset-name random --random-input-len 7680 --random-output-len 256 --ignore-eos"; C="1 8 32";;
sg2) B="--dataset-name sharegpt --dataset-path $SG";;
dec4k) B="--dataset-name random --random-input-len 256 --random-output-len 4096 --ignore-eos";;
dec8k) B="--dataset-name random --random-input-len 256 --random-output-len 7680 --ignore-eos"; C="1 8 32";;
sgt0) B="--dataset-name sharegpt --dataset-path $SG --temperature 0";; esac
P2="1 2"; case $k in dec*) P2=2;; esac
for p in $P2; do [ $p = 2 ] && echo "$N.$k warm_line $(wc -l < $R/$N.serve.log)" >> $R/status
for c in $C; do n=$(( c*4 > 64 ? c*4 : 64 )); case $k in dec*) n=$(( c*2 > 8 ? c*2 : 8 ));; esac; timeout 1800 ~/venv/bin/vllm bench serve --model $M $B --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.$k.c$c.json > $R/$N.$k.c$c.log 2>&1; done; done
echo "$N.$k end_line $(wc -l < $R/$N.serve.log)" >> $R/status; done
echo "$N done" >> $R/status; kill $P; sleep 15; pkill -f "[V]LLM::"
