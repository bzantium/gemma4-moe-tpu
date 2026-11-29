# Every server start of the sprint, as it ran. Not maintained and not meant to be run.
# Drivers first (the serve and benchmark command each queue line calls), then the queues:
# each line X "<env>" "<presets>" <run name> <flags> is one server start. Search for a run name.

# ===== cloudshell/run.sh =====
#!/bin/bash
# run.sh NAME [serve flags]: start vllm serve, sweep concurrency with vllm bench serve
N=$1; shift; R=~/res; mkdir -p $R; M=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
rm -rf ~/.cache/vllm /tmp/* 2>/dev/null; export VLLM_DISABLE_COMPILE_CACHE=1
pkill -f "[v]llm serve"; pkill -f "[V]LLM::"; for i in $(seq 24); do sudo lsof /dev/vfio/* >/dev/null 2>&1 || break; sleep 5; done; pkill -9 -f "[V]LLM::"; sleep 5; T0=$(date +%s)
~/venv/bin/vllm serve $M --kv-cache-dtype fp8 --no-enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.8 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' "$@" > $R/$N.serve.log 2>&1 &
P=$!
until curl -sf localhost:8000/health >/dev/null; do kill -0 $P 2>/dev/null || { echo "$N FAIL_START" >> $R/status; exit 1; }; sleep 15; done
echo "$N startup_s $(( $(date +%s) - T0 ))" >> $R/status
for c in 1 8 32 64; do n=$(( c*4 > 64 ? c*4 : 64 )); timeout 1500 ~/venv/bin/vllm bench serve --model $M --dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos \
  --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.c$c.json > $R/$N.c$c.log 2>&1; done
echo "$N done" >> $R/status; kill $P; sleep 15; pkill -f "[V]LLM::"

# ===== cloudshell/run4d.sh =====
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

# ===== cloudshell/run4r.sh =====
#!/bin/bash
# run4r.sh = run4x.sh plus preset lctx (7,680-token prompts, 256 out, c=1/8/32: decode near --max-model-len 8192).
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
sgt0) B="--dataset-name sharegpt --dataset-path $SG --temperature 0";; esac
for p in 1 2; do [ $p = 2 ] && echo "$N.$k warm_line $(wc -l < $R/$N.serve.log)" >> $R/status
for c in $C; do n=$(( c*4 > 64 ? c*4 : 64 )); timeout 1800 ~/venv/bin/vllm bench serve --model $M $B --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.$k.c$c.json > $R/$N.$k.c$c.log 2>&1; done; done
echo "$N.$k end_line $(wc -l < $R/$N.serve.log)" >> $R/status; done
echo "$N done" >> $R/status; kill $P; sleep 15; pkill -f "[V]LLM::"

# ===== cloudshell/run4s.sh =====
#!/bin/bash
# run4s.sh = run4r.sh plus preset sg2 (a second ShareGPT sweep on the same server, for run-to-run spread).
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
sgt0) B="--dataset-name sharegpt --dataset-path $SG --temperature 0";; esac
for p in 1 2; do [ $p = 2 ] && echo "$N.$k warm_line $(wc -l < $R/$N.serve.log)" >> $R/status
for c in $C; do n=$(( c*4 > 64 ? c*4 : 64 )); timeout 1800 ~/venv/bin/vllm bench serve --model $M $B --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.$k.c$c.json > $R/$N.$k.c$c.log 2>&1; done; done
echo "$N.$k end_line $(wc -l < $R/$N.serve.log)" >> $R/status; done
echo "$N done" >> $R/status; kill $P; sleep 15; pkill -f "[V]LLM::"

# ===== cloudshell/run4w.sh =====
#!/bin/bash
# run.sh NAME [serve flags]: start vllm serve, sweep concurrency with vllm bench serve
N=$1; shift; R=~/res; mkdir -p $R; M=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
rm -rf ~/.cache/vllm /tmp/* 2>/dev/null; export VLLM_DISABLE_COMPILE_CACHE=1
pkill -f "[v]llm serve"; pkill -f "[V]LLM::"; for i in $(seq 24); do sudo lsof /dev/vfio/* >/dev/null 2>&1 || break; sleep 5; done; pkill -9 -f "[V]LLM::"; sleep 5; T0=$(date +%s)
~/venv/bin/vllm serve $M --kv-cache-dtype fp8 --no-enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.8 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' "$@" > $R/$N.serve.log 2>&1 &
P=$!
until curl -sf localhost:8000/health >/dev/null; do kill -0 $P 2>/dev/null || { echo "$N FAIL_START" >> $R/status; exit 1; }; sleep 15; done
echo "$N startup_s $(( $(date +%s) - T0 ))" >> $R/status
for c in 1 8 32 64 1 8 32 64; do n=$(( c*4 > 64 ? c*4 : 64 )); timeout 1500 ~/venv/bin/vllm bench serve --model $M --dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos \
  --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.c$c.json > $R/$N.c$c.log 2>&1; done
echo "$N done" >> $R/status; kill $P; sleep 15; pkill -f "[V]LLM::"

# ===== cloudshell/run4wb.sh =====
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

# ===== cloudshell/run4x.sh =====
#!/bin/bash
# run4x.sh NAME [serve flags]. env K="preset ..." (r256 in4k sg sgt0 gsm prof), MODEL overrides the checkpoint,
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
sgt0) B="--dataset-name sharegpt --dataset-path $SG --temperature 0";; esac
for p in 1 2; do [ $p = 2 ] && echo "$N.$k warm_line $(wc -l < $R/$N.serve.log)" >> $R/status
for c in $C; do n=$(( c*4 > 64 ? c*4 : 64 )); timeout 1800 ~/venv/bin/vllm bench serve --model $M $B --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.$k.c$c.json > $R/$N.$k.c$c.log 2>&1; done; done
echo "$N.$k end_line $(wc -l < $R/$N.serve.log)" >> $R/status; done
echo "$N done" >> $R/status; kill $P; sleep 15; pkill -f "[V]LLM::"

# ===== run.sh =====
#!/bin/bash
# run.sh NAME [serve flags]: start vllm serve, sweep concurrency with vllm bench serve
N=$1; shift; R=~/res; mkdir -p $R; M=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
rm -rf ~/.cache/vllm /tmp/* 2>/dev/null; export VLLM_DISABLE_COMPILE_CACHE=1
pkill -f "[v]llm serve"; sleep 5; T0=$(date +%s)
~/venv/bin/vllm serve $M --kv-cache-dtype fp8 --no-enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.8 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' "$@" > $R/$N.serve.log 2>&1 &
P=$!
until curl -sf localhost:8000/health >/dev/null; do kill -0 $P 2>/dev/null || { echo "$N FAIL_START" >> $R/status; exit 1; }; sleep 15; done
echo "$N startup_s $(( $(date +%s) - T0 ))" >> $R/status
for c in 1 8 32 64; do n=$(( c*4 > 64 ? c*4 : 64 )); timeout 1500 ~/venv/bin/vllm bench serve --model $M --dataset-name random --random-input-len 256 --random-output-len 128 --ignore-eos \
  --num-prompts $n --max-concurrency $c --save-result --result-dir $R --result-filename $N.c$c.json > $R/$N.c$c.log 2>&1; done
echo "$N done" >> $R/status; kill $P; sleep 15

# ===== run1.sh =====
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

# ===== queue.sh =====
# Runs every v6e-4 configuration once; reruns skip the ones marked done in ~/res/status,
# so after a Spot preemption copy ~/res back and start this again.
R(){ grep -q "^$1 done" ~/res/status 2>/dev/null || bash ~/run.sh "$@"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
until grep -q PIP_OK ~/setup.log; do sleep 20; done; export HF_XET_HIGH_PERFORMANCE=1
for m in RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic google/gemma-4-26B-A4B-it-assistant; do ~/venv/bin/hf download $m >/dev/null 2>>~/dl.err; done; echo DL_OK >> ~/setup.log
R tp4-ep --tensor-parallel-size 4 --enable-expert-parallel
R tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP"
R tp4 --tensor-parallel-size 4
R dp4-ep --data-parallel-size 4 --enable-expert-parallel
R dp2-tp2-ep --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE_DONE >> ~/res/status

# ===== queue1.sh =====
# v6e-1 MTP fix queue: patch the drafter head loading, then MTP (patched) and the no-spec baseline.
R(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run1.sh "${@:2}"; }
~/venv/bin/python ~/patch_mtp_head.py >> ~/res/status 2>&1
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R Q=1 v1-mtp4-fix --speculative-config "$SP"
R Q=1 v1-base
echo QUEUE1_DONE >> ~/res/status

# ===== queue2.sh =====
# EP retries: the default SparseCore ragged_gather_reduce v2 kernel asserts on v6e
# (num_row_partitions=16 must be <= num_simd_lanes=8), so try v3 and then SparseCore off.
until grep -q QUEUE_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
R RAGGED_GATHER_REDUCE_VERSION=v3 tp4-ep-v3 --tensor-parallel-size 4 --enable-expert-parallel
R USE_MOE_SPARSE_CORE=0 tp4-ep-nosc --tensor-parallel-size 4 --enable-expert-parallel
if grep -q "^tp4-ep-v3 done" ~/res/status; then E=RAGGED_GATHER_REDUCE_VERSION=v3; X=v3; else E=USE_MOE_SPARSE_CORE=0; X=nosc; fi
R $E dp4-ep-$X --data-parallel-size 4 --enable-expert-parallel
R $E dp2-tp2-ep-$X --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE2_DONE >> ~/res/status

# ===== queue3.sh =====
# Reruns with --gpu-memory-utilization 0.8: at the default, tp4-mtp4 failed to reserve 1 GiB HBM
# for the sampler program after the KV cache was allocated.
until grep -q QUEUE2_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$1 done" ~/res/status || bash ~/run.sh "$@"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R tp4 --tensor-parallel-size 4
R tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP"
echo QUEUE3_DONE >> ~/res/status

# ===== queue4.sh =====
# Clean rerun after the boot disk filled up: ~/.cache/vllm grew to 55 GB across configs and
# later servers died before logging anything. run.sh now clears that cache when < 25 GB is free.
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R Q=1 tp4 --tensor-parallel-size 4
R Q=1 tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP"
R USE_MOE_SPARSE_CORE=0 tp4-ep-nosc --tensor-parallel-size 4 --enable-expert-parallel
R RAGGED_GATHER_REDUCE_VERSION=v3 tp4-ep-v3 --tensor-parallel-size 4 --enable-expert-parallel
R USE_MOE_SPARSE_CORE=0 dp4-ep-nosc --data-parallel-size 4 --enable-expert-parallel
R USE_MOE_SPARSE_CORE=0 dp2-tp2-ep-nosc --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE4_DONE >> ~/res/status

# ===== queue5.sh =====
# MTP retries with more HBM headroom: at --gpu-memory-utilization 0.8 the drafter path
# still failed to reserve 4 GiB (1.7 GiB free). The later flag on the command line wins.
until grep -q QUEUE4_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R Q=1 tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP" --gpu-memory-utilization 0.6
R Q=1 tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP" --gpu-memory-utilization 0.5
R USE_MOE_SPARSE_CORE=0 tp4-ep-mtp4 --tensor-parallel-size 4 --enable-expert-parallel --speculative-config "$SP" --gpu-memory-utilization 0.6
echo QUEUE5_DONE >> ~/res/status

# ===== queue6.sh =====
# DP retries: dp4-ep-nosc timed out at the default VLLM_ENGINE_READY_TIMEOUT_S=600 while four
# engines compiled in parallel.
until grep -q QUEUE5_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }; E="USE_MOE_SPARSE_CORE=0 VLLM_ENGINE_READY_TIMEOUT_S=3600"
R "$E" dp2-tp2-ep-nosc --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
R "$E" dp4-ep-nosc --data-parallel-size 4 --enable-expert-parallel
echo QUEUE6_DONE >> ~/res/status

# ===== queue8.sh =====
# v6e-8 runs, with the fixes learned on v6e-4: SparseCore MoE off for EP, a long engine-ready
# timeout for DP, and no MTP (0 accepted draft tokens on v6e-4).
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
R Q=1 tp8 --tensor-parallel-size 8
R USE_MOE_SPARSE_CORE=0 tp8-ep-nosc --tensor-parallel-size 8 --enable-expert-parallel
R "USE_MOE_SPARSE_CORE=0 VLLM_ENGINE_READY_TIMEOUT_S=3600" dp2-tp4-ep-nosc --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE8_DONE >> ~/res/status

# ===== queues/flex4_qfend.sh =====
# First flex: the final-config row, the PR test and the static-verify row moved to the second flex (qg1).
# After qfk3 (k=4, 1k output) this flex only signals the end, so the reaper pulls and deletes it.
until grep -q QFK3DONE ~/res/status; do sleep 30; done
echo "QFK4DONE (moved to flex g)" >> ~/res/status; echo QFX1129DONE >> ~/res/status

# ===== queues/flex4_qfk.sh =====
# Flex v6e-4 after its q2r rows: the second half of the kernel / settings sweep (moved from VM1).
until grep -q Q2RROWS ~/res/status; do sleep 30; done
SP=$(~/venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
[ -f ~/kp/pkg/vllm_torchtpu/envs.py ] || { mkdir -p ~/kp/pkg && cp -r $SP/vllm_torchtpu ~/kp/pkg/ && ~/venv/bin/python ~/rpa_decode_blocks_patch.py ~/kp/pkg; }
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "$K" r256 w4k-i8-base-f $EP
X "$K TPU_SAMPLER_TOPK_CANDIDATES=128" r256 w4k-i8-topk128 $EP
X "$K TPU_RPA_DECODE_BLOCKS=1024,512" r256 w4k-i8-rpa1024x512 $EP
X "$K TPU_RPA_DECODE_BLOCKS=2048,256" r256 w4k-i8-rpa2048x256 $EP
echo QFKDONE >> ~/res/status

# ===== queues/flex4_qfk2.sh =====
# Flex after qfk: retry the BF16 + MTP k=1 4k-input / greedy row (its server was killed while skipping a duplicate row).
until grep -q QFKDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep-mtp1 $EP $M "${S}1}"
echo QFK2DONE >> ~/res/status

# ===== queues/flex4_qfk3.sh =====
# Flex after qfk2: MTP depth with the kernel fixes (decode blocks 8192,512 + skip padded MoE tokens).
# k+1 = 4 or 8 fills the token-padding buckets (16, 32, ..., 2048) at c=32/64; k=4 (5 tokens/seq) pads 320 -> 512 at c=64.
# o1k = random 256 in / 1024 out: longer decodes. Long rows stay on the flex VM (not preemptible); VM1 runs k=7 short rows.
until grep -q QFK2DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$K" o1k w4k-i8-fix $EP
X "$K" "r256 sg o1k" w4k-i8-fix-mtp3 $EP $M "$(S 3)"
X "$K" o1k w4k-i8-fix-mtp7-o $EP $M "$(S 7)"
X "$K" "o1k" w4k-i8-fix-mtp1 $EP $M "$(S 1)"
X "$K" "o1k" w4k-i8-fix-mtp4 $EP $M "$(S 4)"
echo QFK3DONE >> ~/res/status

# ===== queues/flex4_qfk4.sh =====
# Flex after qfk3: the final configuration, all three fixes (decode blocks 8192,512 + skip padded MoE tokens +
# sampler top-k candidates 128, exact for Gemma's default top_k=64), accuracy and both datasets.
until grep -q QFK3DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
X "$K" "gsm r256 sg" w4k-i8-best $EP
echo QFK4DONE >> ~/res/status

# ===== queues/flex4_qfp.sh =====
# Flex after qfx: XProf of MTP k=3 (decode fix + skip), mixed verify path vs static verify pass. Marker: QFP1129DONE.
until grep -q QFX1129DONE ~/res/status; do sleep 30; done
cd ~
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp2/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "$K" prof w4k-i8-fix-mtp3-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-prof
X "$K TPU_SPEC_STATIC_VERIFY_Q_LEN=4" prof w4k-i8-fix-mtp3-sv-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-sv-prof
echo QFP1129DONE >> ~/res/status

# ===== queues/flex4_qfx.sh =====
# Flex after qfk4 (VM1 was deleted early): the RPA decode-block PR's TPU test, and MTP k=3 with the static verify
# pass (compare with w4k-i8-fix-mtp3 from qfk3). Done marker is unique: QFX1129DONE.
until grep -q QFK4DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10
cd ~/rt/t && PYTHONPATH=~/rt/pkg timeout 1200 ~/venv/bin/python -m pytest -q -p no:cacheprovider -W ignore -rA test_rpa_decode_block_sizes.py > ~/res/rpa_pr_test.log 2>&1
echo "rpa-pr-test $(grep -E "passed|failed" ~/res/rpa_pr_test.log | tail -1)" >> ~/res/status
cd ~
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp2/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
X "$K TPU_SPEC_STATIC_VERIFY_Q_LEN=4" r256 w4k-i8-fix-mtp3-sv $EP $M '{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
echo QFX1129DONE >> ~/res/status

# ===== queues/flexg_qg1.sh =====
# Flex g (second flex): rows moved off the first flex, plus clean baselines for the MTP comparisons. Marker: QG1DONE.
cd ~
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
# 1. Final configuration: all three fixes, accuracy, both datasets and 1k output.
X "PYTHONPATH=$HOME/kp/pkg $B TPU_SAMPLER_TOPK_CANDIDATES=128" "gsm r256 sg o1k" w4k-i8-best $EP
# 2. Decode fix + skip, no MTP, on random and ShareGPT (the baseline the MTP rows below compare with).
X "PYTHONPATH=$HOME/kp/pkg $B" "r256 sg" w4k-i8-fixb $EP
# 3. RPA decode-block PR: TPU test.
pkill -f "[v]llm serve"; sleep 10
cd ~/rt/t 2>/dev/null && PYTHONPATH=~/rt/pkg timeout 1200 ~/venv/bin/python -m pytest -q -p no:cacheprovider -W ignore -rA test_rpa_decode_block_sizes.py > ~/res/rpa_pr_test.log 2>&1
echo "rpa-pr-test $(grep -E "passed|failed|error" ~/res/rpa_pr_test.log | tail -1)" >> ~/res/status; cd ~
# 4. MTP k=1 and k=3, mixed verify path vs static verify pass, same fixes.
X "PYTHONPATH=$HOME/kp2/pkg $B" "r256" w4k-i8-fixb-mtp1 $EP $M "$(S 1)"
X "PYTHONPATH=$HOME/kp2/pkg $B TPU_SPEC_STATIC_VERIFY_Q_LEN=4" "r256 sg" w4k-i8-fix-mtp3-sv $EP $M "$(S 3)"
echo QG1DONE >> ~/res/status

# ===== queues/flexg_qg2.sh =====
# Flex g after qg1: no-MTP 1k-output row without the sampler switch, on this VM, to check the one-request
# gap between w4k-i8-best (255) and w4k-i8-fix on the first flex (292). Marker: QG2DONE.
until grep -q QG1DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
B="FAST_START=1 USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
X "PYTHONPATH=$HOME/kp/pkg $B" "o1k" w4k-i8-fixb-o --tensor-parallel-size 4 --enable-expert-parallel
echo QG2DONE >> ~/res/status

# ===== queues/flexh_qh1.sh =====
# Flex h (third flex): the rows that failed on flex g when its TPU runtime stopped starting
# (START_SESSION failed). Marker: QH1DONE.
cd ~
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
# 1. RPA decode-block PR: TPU test (first, it needs no server).
cd ~/rt/t && PYTHONPATH=~/rt/pkg timeout 1200 ~/venv/bin/python -m pytest -q -p no:cacheprovider -W ignore -rA test_rpa_decode_block_sizes.py > ~/res/rpa_pr_test.log 2>&1
echo "rpa-pr-test $(grep -E "passed|failed|error" ~/res/rpa_pr_test.log | tail -1)" >> ~/res/status; cd ~
# 2. Decode fix + skip, no MTP: the same-VM baseline for the MTP rows and for the one-request 1k-output gap.
X "PYTHONPATH=$HOME/kp/pkg $B" "r256 sg o1k" w4k-i8-fixb $EP
# 3. MTP k=3 with the static verify pass (compare with w4k-i8-fix-mtp3, mixed path).
X "PYTHONPATH=$HOME/kp2/pkg $B TPU_SPEC_STATIC_VERIFY_Q_LEN=4" "r256 sg" w4k-i8-fix-mtp3-sv $EP $M "$(S 3)"
echo QH1DONE >> ~/res/status

# ===== queues/flexh_qh2.sh =====
# Flex h after qh1: the final configuration again, on this VM. On flex g it was ~11% slower than the
# no-sampler-switch baseline at one request (250 vs 281); flex g's TPU failed right after. Marker: QH2DONE.
until grep -q QH1DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
B="FAST_START=1 USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
X "PYTHONPATH=$HOME/kp/pkg $B TPU_SAMPLER_TOPK_CANDIDATES=128" "r256 sg" w4k-i8-best-h --tensor-parallel-size 4 --enable-expert-parallel
echo QH2DONE >> ~/res/status

# ===== queues/flexh_qh3.sh =====
# Flex h after qh2: MTP with all three fixes. The profile of MTP k=3 at 64 requests showed 9.6 of 31 ms per
# step in the rejection sampler's full-vocab top-k/top-p bisection; the earlier MTP rows ran without
# TPU_SAMPLER_TOPK_CANDIDATES, which the rejection sampler also honors. Marker: QH3DONE.
until grep -q QH2DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "gsm r256 sg o1k" w4k-i8-best-mtp3 $EP $M "$(S 3)"
echo QH3DONE >> ~/res/status

# ===== queues/flexh_qh3b.sh =====
# Flex h: MTP k=3 with all three fixes, WITHOUT FAST_START. Every MTP server started with FAST_START
# (compile peer replay) accepted 0% of drafts while the target stayed correct (GSM8K 96.44%).
# Replaces qh3; signals QH3DONE so qh4 still follows.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B0="USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
B="PYTHONPATH=$HOME/kp/pkg $B0 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "r256 sg o1k" w4k-i8-best-mtp3n $EP $M "$(S 3)"
echo QH3DONE >> ~/res/status

# ===== queues/flexh_qh4.sh =====
# Flex h after qh3: the final configuration on 1k output, on a healthy VM (flex g's row was taken just before
# its TPU failed, and its other rows read low). Marker: QH4DONE.
until grep -q QH3DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
X "$B" "o1k" w4k-i8-best-ho --tensor-parallel-size 4 --enable-expert-parallel
echo QH4DONE >> ~/res/status

# ===== queues/flexi_qi1.sh =====
# Flex i: XProf of MTP k=3 (mixed path vs static verify pass), then the verify-kernel scaling benchmark.
# Both were lost when the spot was preempted. Marker: QI1DONE.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="FAST_START=1 PYTHONPATH=$HOME/kp2/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "$K" prof w4k-i8-fix-mtp3-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-prof
X "$K TPU_SPEC_STATIC_VERIFY_Q_LEN=4" prof w4k-i8-fix-mtp3-sv-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-sv-prof
pkill -f "[v]llm serve"; sleep 10; : > ~/res/bench_verify2.log
for env in "" "TPU_RPA_DECODE_BLOCKS=8192,512"; do for n in 16 64 128; do
  echo "env=[$env]" >> ~/res/bench_verify2.log
  env $env PYTHONPATH=$HOME/kp/pkg timeout 900 ~/venv/bin/python ~/bench_rpa_verify.py --layer sliding --kv-len 384 --seqs $n --variants mixed,static,decode1 2>&1 | grep -v -i warning >> ~/res/bench_verify2.log
done; done
echo QI1DONE >> ~/res/status

# ===== queues/flexi_qi2.sh =====
# Flex i after qi1: MTP k=7 and k=1 with all three fixes (see flexh_qh3.sh). Marker: QI2DONE.
until grep -q QI1DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "o1k sg" w4k-i8-best-mtp7 $EP $M "$(S 7)"
X "$B" "r256 sg" w4k-i8-best-mtp1 $EP $M "$(S 1)"
echo QI2DONE >> ~/res/status

# ===== queues/flexi_qi2b.sh =====
# Flex i: MTP rows WITHOUT FAST_START (see flexh_qh3b.sh). Replaces qi2. Marker: QI2DONE.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B0="USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
B="PYTHONPATH=$HOME/kp/pkg $B0 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "o1k sg" w4k-i8-best-mtp7n $EP $M "$(S 7)"
X "PYTHONPATH=$HOME/kp2/pkg $B0 TPU_SPEC_STATIC_VERIFY_Q_LEN=4" "r256 sg" w4k-i8-fix-mtp3-svn $EP $M "$(S 3)"
X "$B" "r256 sg" w4k-i8-best-mtp1n $EP $M "$(S 1)"
echo QI2DONE >> ~/res/status

# ===== queues/flexr_qr1.sh =====
# Flex r: #3878 on current main, before (main) and after (PR), no other patches. Marker: QR1DONE.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
BF="MODEL=google/gemma-4-26B-A4B-it"
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
(cd ~/ab/pr && PYTHONPATH=$HOME/ab/pr timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_pr.log 2>&1; echo "pytest $(tail -1 ~/res/pytest_pr.log)" >> ~/res/status)
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx gsm" ab-$v-i8 $EP; done
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $BF" "r256 gsm" ab-$v-bf16 $EP; done
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" prof ab-$v-i8-prof $EP $PF $HOME/prof/ab-$v-i8-prof; done
echo QR1DONE >> ~/res/status

# ===== queues/flexr_qr10.sh =====
# Flex r after qr9: rerun the tests on pr / prw / prf with the sliding-window parity case fixed (fresh inputs per call,
# since the kernel donates the KV cache). Marker: QR10DONE.
until grep -q QR9DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
for v in pr prw prf; do cp ~/test_rpa_v4.py ~/ab/$v/tests/kernels/test_rpa_decode_block_sizes.py
  (cd ~/ab/$v && PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_$v.v4.log 2>&1; echo "pytest4_$v $(grep -E 'passed|failed' ~/res/pytest_$v.v4.log | tail -1)" >> ~/res/status); done
echo QR10DONE >> ~/res/status

# ===== queues/flexr_qr2.sh =====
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

# ===== queues/flexr_qr3.sh =====
# Flex r after qr2: rerun the PR's tests with the fp8 parity check fixed (~/test_rpa_v2.py). Marker: QR3DONE.
until grep -q QR2DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
cp ~/test_rpa_v2.py ~/ab/pr/tests/kernels/test_rpa_decode_block_sizes.py
(cd ~/ab/pr && PYTHONPATH=$HOME/ab/pr timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_pr2.log 2>&1; echo "pytest2 $(grep -E 'passed|failed' ~/res/pytest_pr2.log | tail -1)" >> ~/res/status)
echo QR3DONE >> ~/res/status

# ===== queues/flexr_qr4.sh =====
# Flex r after qr3: the PR with a 1,024- and a 2,048-token decode chunk (_DECODE_BKV_CSZ), random 256/128 and long
# context. With 512, long-context decode came out 1-5% slower than main; a wider chunk may keep the short-sequence gain. Marker: QR4DONE.
until grep -q QR3DONE ~/res/status; do sleep 30; done
for c in 1024 2048; do rm -rf ~/ab/pr$c; cp -r ~/ab/pr ~/ab/pr$c; sed -i "s/^_DECODE_BKV_CSZ = 512$/_DECODE_BKV_CSZ = $c/" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py
  grep -q "^_DECODE_BKV_CSZ = $c$" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py && echo "pr$c csz ok" >> ~/res/status; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
for c in 1024 2048; do X "FAST_START=1 PYTHONPATH=$HOME/ab/pr$c USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-pr$c-i8 $EP; done
echo QR4DONE >> ~/res/status

# ===== queues/flexr_qr5.sh =====
# Flex r after qr4: kernel-only decode timing against KV length and chunk (bench_rpa_decode_len.py) for the PR kernel and
# for ~/ab/prx (the PR plus: chunks fully inside the KV length skip the causal and KV-length masks), the PR tests on prx,
# then prx end to end (r256, lctx). Marker: QR5DONE.
until grep -q QR4DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
mkdir -p ~/ab/prx && tar -xzf ~/ab_prx.tgz -C ~/ab/prx && cp -r ~/ab/pr/tests ~/ab/prx/
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"); (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prx/ \;)
for v in pr prx; do for l in sliding global; do PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer $l > ~/res/bench_decode_len_${v}_$l.txt 2>&1; done; done
echo "bench_decode_len done" >> ~/res/status
(cd ~/ab/prx && PYTHONPATH=$HOME/ab/prx timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_prx.log 2>&1; echo "pytest_prx $(grep -E 'passed|failed' ~/res/pytest_prx.log | tail -1)" >> ~/res/status)
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prx USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-prx-i8 $EP
echo QR5DONE >> ~/res/status

# ===== queues/flexr_qr6.sh =====
# Flex r after qr1, replacing qr2-qr5 (same steps, kernel work first): kernel-only decode timing for the PR and prx
# (interior chunks skip the masks), tests on both, prx end to end, the 1,024/2,048-chunk PR variants, then MTP k=3 on
# main and the PR (drafter's capped KV block path). Marker: QR6DONE.
until grep -q QR1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
mkdir -p ~/ab/prx && tar -xzf ~/ab_prx.tgz -C ~/ab/prx && cp ~/test_rpa_v2.py ~/ab/pr/tests/kernels/test_rpa_decode_block_sizes.py && cp -r ~/ab/pr/tests ~/ab/prx/
(cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prx/ \;)
for v in pr prx; do for l in sliding global; do PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer $l > ~/res/bench_decode_len_${v}_$l.txt 2>&1; done; done
echo "bench_decode_len done" >> ~/res/status
for v in pr prx; do (cd ~/ab/$v && PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_$v.v2.log 2>&1; echo "pytest_$v $(grep -E 'passed|failed' ~/res/pytest_$v.v2.log | tail -1)" >> ~/res/status); done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prx USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-prx-i8 $EP
for c in 1024 2048; do rm -rf ~/ab/pr$c; cp -r ~/ab/pr ~/ab/pr$c; sed -i "s/^_DECODE_BKV_CSZ = 512$/_DECODE_BKV_CSZ = $c/" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py
  grep -q "^_DECODE_BKV_CSZ = $c$" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py && X "FAST_START=1 PYTHONPATH=$HOME/ab/pr$c USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-pr$c-i8 $EP; done
for v in main pr; do sed -i 's/any(key in name for key in shared_keys)$/any(key in name for key in shared_keys if key != "embed_tokens")/' ~/ab/$v/vllm_torchtpu/spec_decode/eagle3.py; done
G=$SP/vllm/model_executor/models/gemma4_mtp.py; grep -q '"model.embed_tokens.": "lm_head."' $G || sed -i 's/"pre_projection.": "model.pre_projection.",/&\n            "model.embed_tokens.": "lm_head.",/' $G
~/venv/bin/hf download google/gemma-4-26B-A4B-it-assistant >/dev/null 2>&1
SPC='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" r256 ab-$v-i8-mtp3 $EP --gpu-memory-utilization 0.6 --speculative-config "$SPC"; done
echo QR6DONE >> ~/res/status

# ===== queues/flexr_qr7.sh =====
# Flex r after qr6: ~/ab/prw = the PR plus a sliding-window start chunk (decode skips compute chunks no query can see).
# Kernel-only timing with the Gemma 4 sliding window (1,024) for one-chunk / PR / prw, the PR tests on prw, then prw end
# to end with GSM8K. Marker: QR7DONE.
until grep -q QR6DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
mkdir -p ~/ab/prw && tar -xzf ~/ab_prw.tgz -C ~/ab/prw && cp -r ~/ab/pr/tests ~/ab/prw/ && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prw/ \;)
for v in pr prw; do PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer sliding --window 1024 > ~/res/bench_decode_len_${v}_sliding_w1024.txt 2>&1; done
echo "bench_decode_len_w done" >> ~/res/status
(cd ~/ab/prw && PYTHONPATH=$HOME/ab/prw timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_prw.log 2>&1; echo "pytest_prw $(grep -E 'passed|failed' ~/res/pytest_prw.log | tail -1)" >> ~/res/status)
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prw USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx gsm" ab-prw-i8 $EP
echo QR7DONE >> ~/res/status

# ===== queues/flexr_qr8.sh =====
# Flex r after qr7: dec8k (256 in / 7,680 out, c=1/8/32) for main, the PR and prw, INT8, same VM; r256 first (warm).
# dec4k runs on flex s (qs3). Marker: QR8DONE.
until grep -q QR7DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4d.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
for v in main pr prw; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" "r256 dec8k" ab-$v-i8-d8 $EP; done
echo QR8DONE >> ~/res/status

# ===== queues/flexr_qr9.sh =====
# Flex r after qr7 (replaces qr8): ~/ab/prf = prw plus a sliding-window fetch start (pages before the first visible compute
# chunk are not copied from HBM). Kernel-only timing (window 1,024), the tests with a new sliding-window parity case on
# pr / prw / prf, then prf end to end (r256, lctx, GSM8K). Marker: QR9DONE.
until grep -q QR7DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
mkdir -p ~/ab/prf && tar -xzf ~/ab_prf.tgz -C ~/ab/prf && cp -r ~/ab/pr/tests ~/ab/prf/ && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prf/ \;)
PYTHONPATH=$HOME/ab/prf timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer sliding --window 1024 > ~/res/bench_decode_len_prf_sliding_w1024.txt 2>&1
echo "bench_decode_len_prf done" >> ~/res/status
for v in pr prw prf; do cp ~/test_rpa_v3.py ~/ab/$v/tests/kernels/test_rpa_decode_block_sizes.py
  (cd ~/ab/$v && PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_$v.v3.log 2>&1; echo "pytest3_$v $(grep -E 'passed|failed' ~/res/pytest_$v.v3.log | tail -1)" >> ~/res/status); done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prf USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx gsm" ab-prf-i8 $EP
echo QR9DONE >> ~/res/status

# ===== queues/flexs_qs1.sh =====
# qs1: (B) final configuration, no MTP / k=3 / k=7, ShareGPT twice on one server (sg, sg2) plus GSM8K with a working
# drafter; (A) the blog's "Try it yourself" block verbatim in a fresh venv; (C) XProf of k=3 with accepted drafts. Marker: QS1DONE.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4s.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "$B" "sg sg2 gsm" s-best $EP
X "$B" "sg sg2 gsm" s-best-mtp3 $EP $M "$(S 3)"
X "$B" "sg sg2 gsm" s-best-mtp7 $EP $M "$(S 7)"
grep -q "^tryit done" ~/res/status || bash ~/tryit.sh
X "$B" prof s-best-mtp3-prof $EP $M "$(S 3)" $PF $HOME/prof/s-best-mtp3-prof
echo QS1DONE >> ~/res/status

# ===== queues/flexs_qs2.sh =====
# Flex s after qs1: long decode (dec4k, dec8k) for vllm-torchtpu main, the PR (#3878) and prw (the PR plus the
# sliding-window start chunk), INT8, no other patches; r256 first (also warms the server). Marker: QS2DONE.
until grep -q QS1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
for v in main pr prw; do rm -rf ~/ab/$v; mkdir -p ~/ab/$v && tar -xzf ~/ab_$v.tgz -C ~/ab/$v && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/$v/ \;); done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4d.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
for v in main pr prw; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" "r256 dec4k dec8k" ab-$v-i8-dec $EP; done
echo QS2DONE >> ~/res/status

# ===== queues/flexs_qs3.sh =====
# Flex s after qs1 (replaces qs2): dec4k (256 in / 4,096 out) for main, the PR (#3878) and prw (PR + sliding-window
# start chunk), INT8, same VM; r256 first (warm + short-sequence check). dec8k runs on flex r (qr8). Marker: QS3DONE.
until grep -q QS1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
for v in main pr prw; do rm -rf ~/ab/$v; mkdir -p ~/ab/$v && tar -xzf ~/ab_$v.tgz -C ~/ab/$v && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/$v/ \;); done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4d.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
for v in main pr prw; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" "r256 dec4k" ab-$v-i8-d4 $EP; done
echo QS3DONE >> ~/res/status

# ===== queues/flexs_qs4.sh =====
# Flex s after qs3: dec4k for prf (prw plus the sliding-window fetch start), same VM as main / pr / prw. Marker: QS4DONE.
until grep -q QS3DONE ~/res/status; do sleep 30; done
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
rm -rf ~/ab/prf; mkdir -p ~/ab/prf && tar -xzf ~/ab_prf.tgz -C ~/ab/prf && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prf/ \;)
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4d.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prf USE_MOE_SPARSE_CORE=0 $I8" "r256 dec4k" ab-prf-i8-d4 $EP
echo QS4DONE >> ~/res/status

# ===== queues/spotk_qk1.sh =====
# Spot k: XProf of MTP k=3 (decode fix + skip), mixed verify path vs static verify pass. Marker: QK1DONE.
cd ~
# Kernel-only microbenchmark first (the server would hold the TPU): verify-step attention variants.
for args in "--layer sliding --kv-len 384" "--layer global --kv-len 384" "--layer sliding --kv-len 1024" "--layer sliding --kv-len 384 --k 1"; do
  PYTHONPATH=$HOME/kp/pkg timeout 900 ~/venv/bin/python ~/bench_rpa_verify.py $args >> ~/res/bench_verify.log 2>&1; echo >> ~/res/bench_verify.log; done
echo "bench_verify done" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="FAST_START=1 PYTHONPATH=$HOME/kp2/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "$K" prof w4k-i8-fix-mtp3-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-prof
X "$K TPU_SPEC_STATIC_VERIFY_Q_LEN=4" prof w4k-i8-fix-mtp3-sv-prof $EP $M "$SP" $PF $HOME/prof/w4k-i8-fix-mtp3-sv-prof
echo QK1DONE >> ~/res/status

# ===== queues/spotk_qk2.sh =====
# Spot k after qk1: the verify-step kernel microbenchmark (fixed: K/V in the cache dtype). Marker: QK2DONE.
until grep -q QK1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; : > ~/res/bench_verify.log
for args in "--layer sliding --kv-len 384" "--layer global --kv-len 384" "--layer sliding --kv-len 1024" "--layer sliding --kv-len 384 --k 1"; do
  PYTHONPATH=$HOME/kp/pkg timeout 900 ~/venv/bin/python ~/bench_rpa_verify.py $args 2>&1 | grep -v -i warning >> ~/res/bench_verify.log; echo >> ~/res/bench_verify.log; done
echo QK2DONE >> ~/res/status

# ===== queues/spotk_qk3.sh =====
# Spot k after qk1: how the verify-step kernel time scales with the number of sequences, and whether the
# decode block fix changes the one-token reference. Marker: QK3DONE.
until grep -q QK1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; : > ~/res/bench_verify2.log
for env in "" "TPU_RPA_DECODE_BLOCKS=8192,512"; do for n in 16 64 128; do
  echo "env=[$env]" >> ~/res/bench_verify2.log
  env $env PYTHONPATH=$HOME/kp/pkg timeout 900 ~/venv/bin/python ~/bench_rpa_verify.py --layer sliding --kv-len 384 --seqs $n --variants mixed,static,decode1 2>&1 | grep -v -i warning >> ~/res/bench_verify2.log
done; done
echo QK3DONE >> ~/res/status

# ===== queues/v6e8_q8b.sh =====
# Second v6e-8 (flex-start, tpu-v6e-8f): BF16 rows and the INT8 layout rows first, then the spot v6e-8 rows as a backstop.
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
H=~/.cache/huggingface/hub; EP="--tensor-parallel-size 8 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
I8="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
# 1. INT8 (the recommended format on v6e)
X "$BF" "r256 sg" w8x-bf16-tp8-ep $EP
X "$BF" "r256 sg" w8x-bf16-tp8-ep-mtp2 $EP $M "${S}2}"
rm -rf $H/models--google--gemma-4-26B-A4B-it
X "$I8" "r256" w8x-i8-dp2-tp4-ep --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel
X "$I8" "r256" w8x-i8-tp8 --tensor-parallel-size 8
X "$I8" "r256" w8x-i8-tp8-ep-mtp4 $EP $M "${S}4}"
X "$I8" "r256 sg" w8x-i8-tp8-ep $EP
X "$I8" "r256 sg" w8x-i8-tp8-ep-mtp2 $EP $M "${S}2}"
X "$I8" "r256" w8x-i8-tp8-ep-mtp1 $EP $M "${S}1}"
echo Q8BDONE >> ~/res/status

# ===== queues/v6e8_q8x.sh =====
# v6e-8 (spot) redo with BF16 and INT8: the earlier v6e-8 rows all used the FP8 checkpoint, which v6e runs in software.
# INT8 = amd/gemma-4-26B-A4B-it-w8a8-llmcompressor through patch_int8_ckpt.py. Rows already marked done are skipped,
# so the keeper can restart this after a preemption.
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
H=~/.cache/huggingface/hub; EP="--tensor-parallel-size 8 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
I8="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
# 1. INT8 (the recommended format on v6e)
X "$I8" "r256 sg" w8x-i8-tp8-ep $EP
X "$I8" "r256 sg" w8x-i8-tp8-ep-mtp2 $EP $M "${S}2}"
X "$I8" "r256" w8x-i8-tp8-ep-mtp1 $EP $M "${S}1}"
X "$I8" "r256" w8x-i8-tp8-ep-mtp4 $EP $M "${S}4}"
X "$I8" "r256" w8x-i8-dp2-tp4-ep --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel
X "$I8" "r256" w8x-i8-tp8 --tensor-parallel-size 8
rm -rf $H/models--amd--gemma-4-26B-A4B-it-w8a8-llmcompressor
# 2. BF16 reference
X "$BF" "r256 sg" w8x-bf16-tp8-ep $EP
X "$BF" "r256 sg" w8x-bf16-tp8-ep-mtp2 $EP $M "${S}2}"
echo Q8XDONE >> ~/res/status

# ===== queues/vm1_q16.sh =====
# VM1 stage 7 (reordered 21:05): INT8 checkpoint + quality first, then INT8 + MTP, then BF16 quality. Runs after q15.
until grep -q Q15DONE ~/res/status; do sleep 60; done
cp ~/run4x.new ~/run4x.sh
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
H=~/.cache/huggingface/hub; EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
FP8="USE_MOE_SPARSE_CORE=0"
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
# 1. INT8 checkpoint: speed + GSM8K
X "$I8A" "r256 sg gsm" w4x-i8ckpt-tp4-ep $EP
# 2. GSM8K for the FP8 checkpoint served as FP8 and requantized to INT8
X "$I8R" "gsm" w4x-int8all-tp4-ep-q $EP
X "$FP8" "gsm" w4x-tp4-ep-q $EP
# 2b. Existing knob: FP8 dense linears as W8A16 (bf16 activations x FP8 weights) for buckets up to 512 rows.
X "$FP8 TPU_FP8_LINEAR_W8A16_MAX_ROWS=512" "r256" w4x-fp8w8a16-tp4-ep $EP
# 3. INT8 + MTP (the requantized FP8 checkpoint, already on disk; the AMD rows follow if the patch works)
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp1 $EP $M "${S}1}"
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp2 $EP $M "${S}2}"
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp4 $EP $M "${S}4}"
rm -rf $H/models--RedHatAI--gemma-4-26B-A4B-it-FP8-dynamic
if grep -q "^w4x-i8ckpt-tp4-ep done" ~/res/status; then
  X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp2 $EP $M "${S}2}"
  X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp4 $EP $M "${S}4}"
fi
rm -rf $H/models--amd--gemma-4-26B-A4B-it-w8a8-llmcompressor
# 4. BF16 GSM8K (the reference)
X "$BF" "gsm" w4x-bf16-tp4-ep-q $EP
echo Q16DONE >> ~/res/status

# ===== queues/vm1_q18.sh =====
# VM1 stage 8: TPU check of the upstream INT8 PR (feat/ct-w8a8-int8) after q16.
# Restores the 0.33.0 files that patch_int8_ckpt.py edited, applies int8_ckpt.diff (no env vars needed),
# runs the quantization unit tests while the TPU is idle, then serves the AMD checkpoint: startup, r256, GSM8K.
until grep -q Q16DONE ~/res/status; do sleep 60; done
SP=$(~/venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
cp -r ~/vm18/orig/. $SP/vllm_torchtpu/ && (cd $SP && patch -p1 --forward < ~/vm18/int8_ckpt.diff) > ~/res/int8pr.patch.log 2>&1 \
  && echo "int8pr patch ok" >> ~/res/status || { echo "INT8PR_PATCH_FAIL" >> ~/res/status; echo Q18DONE >> ~/res/status; exit; }
~/venv/bin/pip install -q pytest > /dev/null 2>&1
(cd ~/vm18 && ~/venv/bin/python -m pytest -q -p no:cacheprovider tests/layers/adapter/quantization/test_int8.py \
  tests/layers/adapter/quantization/test_compressed_tensors.py tests/layers/adapter/quantization/test_compressed_tensors_moe.py) \
  > ~/res/int8pr.pytest.log 2>&1; echo "int8pr pytest $(tail -1 ~/res/int8pr.pytest.log)" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
X "USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors" "r256 gsm" w4x-i8native-tp4-ep $EP
rm -rf ~/.cache/huggingface/hub/models--amd--gemma-4-26B-A4B-it-w8a8-llmcompressor
echo Q18DONE >> ~/res/status

# ===== queues/vm1_q1b.sh =====
# VM1 after q18: AMD INT8 checkpoint + MTP k=2/4, moved off VM5 (VM1 runs the upstream PR diff, so no patch step).
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
sed -i "/(moved to VM4)/d" ~/res/status
X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp2 $EP $M "${S}2}"
X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp4 $EP $M "${S}4}"
echo Q1BDONE >> ~/res/status

# ===== queues/vm1_q1c.sh =====
# VM1 after q1b: BF16 GSM8K first (VM2 is not back), then INT8 (FP8 requantized) + MTP k=2/4.
until grep -q Q1BDONE ~/res/status; do sleep 60; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
X "$BF" "gsm" w4x-bf16-tp4-ep-q $EP
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp2 $EP $M "${S}2}"
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp4 $EP $M "${S}4}"
echo Q1CDONE >> ~/res/status

# ===== queues/vm1_q1e.sh =====
# VM1: end-to-end check of the #3872 review follow-up (private package copy via PYTHONPATH): AMD W8A8 INT8 checkpoint, no env vars, GSM8K + r256.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
X "PYTHONPATH=$HOME/pt/pkg USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors" "gsm r256" w4x-i8pr2-tp4-ep $EP
echo Q1EDONE >> ~/res/status

# ===== queues/vm1_q1k.sh =====
# VM1 after q1e: kernel / settings sweep from the XProf analysis. INT8 (FP8 checkpoint requantized), TP4+EP, r256.
# Private package copy (~/kp/pkg = installed package + rpa_decode_blocks_patch.py) via PYTHONPATH; site-packages untouched.
until grep -q Q1EDONE ~/res/status; do sleep 30; done
SP=$(~/venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
[ -f ~/kp/pkg/vllm_torchtpu/envs.py ] || { mkdir -p ~/kp/pkg && cp -r $SP/vllm_torchtpu ~/kp/pkg/ && ~/venv/bin/python ~/rpa_decode_blocks_patch.py ~/kp/pkg; }
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "$K" r256 w4k-i8-base $EP
X "$K TPU_RPA_DECODE_BLOCKS=8192,512" r256 w4k-i8-rpa8192x512 $EP
X "$K" r256 w4k-i8-mml1k $EP --max-model-len 1024
X "$K TPU_MOE_SKIP_PADDED_TOKENS=1" r256 w4k-i8-skippad $EP
X "$K TPU_SAMPLER_TOPK_CANDIDATES=128" r256 w4k-i8-topk128 $EP
X "$K TPU_RPA_DECODE_BLOCKS=1024,512" r256 w4k-i8-rpa1024x512 $EP
X "$K TPU_RPA_DECODE_BLOCKS=2048,256" r256 w4k-i8-rpa2048x256 $EP
echo Q1KDONE >> ~/res/status

# ===== queues/vm1_q1m.sh =====
# VM1 after the sweep: the decode block-size fix (8192,512) checked for accuracy, on ShareGPT, with MTP k=1, and on BF16.
until grep -q Q1KDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
M="--gpu-memory-utilization 0.6 --speculative-config"
SPEC='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":1}'
RB="TPU_RPA_DECODE_BLOCKS=8192,512"
X "$K $RB" "gsm sg" w4k-i8-rpa $EP
X "$K $RB" "r256 sg" w4k-i8-rpa-mtp1 $EP $M "$SPEC"
X "PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it $RB" r256 w4k-bf16-rpa $EP
echo Q1MDONE >> ~/res/status

# ===== queues/vm1_q1n.sh =====
# VM1 after q1m: the two wins together (decode block fix + skip padded MoE tokens), accuracy and both datasets, then with MTP k=1.
until grep -q Q1SDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
M="--gpu-memory-utilization 0.6 --speculative-config"
SPEC='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":1}'
RB="TPU_RPA_DECODE_BLOCKS=8192,512"
X "$K $RB TPU_MOE_SKIP_PADDED_TOKENS=1" "gsm r256 sg" w4k-i8-rpa-skip $EP
X "$K $RB TPU_MOE_SKIP_PADDED_TOKENS=1" "r256 sg" w4k-i8-rpa-skip-mtp1 $EP $M "$SPEC"
echo Q1NDONE >> ~/res/status

# ===== queues/vm1_q1o.sh =====
# VM1 after q1n: short MTP k=7 rows with both kernel fixes (the long o1k rows run on the flex VM).
until grep -q Q1NDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
X "$K" "r256 sg" w4k-i8-fix-mtp7 $EP $M '{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":7}'
echo Q1ODONE >> ~/res/status

# ===== queues/vm1_q1p.sh =====
# VM1: XProf traces (FP8 started by the first q1p), then INT8 and BF16.
while pgrep -f "run4x.sh w4x-fp8-prof" >/dev/null; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
X "USE_MOE_SPARSE_CORE=0" "prof" w4x-fp8-prof $EP $PF $HOME/prof/w4x-fp8-prof
X "$I8R" "prof" w4x-i8-prof $EP $PF $HOME/prof/w4x-i8-prof
X "$BF" "prof" w4x-bf16-prof $EP $PF $HOME/prof/w4x-bf16-prof
echo Q1PDONE >> ~/res/status

# ===== queues/vm1_q1r.sh =====
# VM1 after the XProf queue: upstream PR #3872 review follow-up tests (private package copy).
until grep -q Q1PDONE ~/res/status; do sleep 30; done
if ! grep -q "^int8pr-r pytest" ~/res/status 2>/dev/null; then
  SP=$(~/venv/bin/python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])'); rm -rf ~/pt && mkdir -p ~/pt/pkg && tar -xzf ~/pt.tgz -C ~/pt
  cp -r $SP/vllm_torchtpu ~/pt/pkg/ && (cd ~/pt/pkg && patch -p1 -s < ~/pt/src.diff) && (cd ~/pt && patch -p1 -s < tests.diff) > ~/res/int8pr-r.patch.log 2>&1
  ~/venv/bin/pip install -q pytest > /dev/null 2>&1
  (cd ~/pt && PYTHONPATH=~/pt/pkg ~/venv/bin/python -m pytest -q -p no:cacheprovider tests/layers/adapter/quantization/test_int8.py tests/layers/adapter/quantization/test_compressed_tensors.py tests/layers/adapter/quantization/test_compressed_tensors_moe.py tests/layers/adapter/quantization/test_fp8.py tests/compilation/test_tpu_compiler.py) > ~/res/int8pr-r.pytest.log 2>&1
  echo "int8pr-r pytest $(tail -1 ~/res/int8pr-r.pytest.log)" >> ~/res/status
fi
echo Q1RDONE >> ~/res/status

# ===== queues/vm1_q1s.sh =====
# VM1 after q1m: MTP verify windows in the static query-length RPA pass (scripts/kernels/static_verify_patch.py,
# ~/kp2/pkg = ~/kp/pkg + that patch), with both kernel fixes. Compare with w4k-i8-rpa-skip-mtp1 (q1n) and w4k-i8-fix-mtp3 (flex).
until grep -q Q1MDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp2/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$K TPU_SPEC_STATIC_VERIFY_Q_LEN=2" "gsm r256" w4k-i8-fix-mtp1-sv $EP $M "$(S 1)"
X "$K TPU_SPEC_STATIC_VERIFY_Q_LEN=4" "gsm r256" w4k-i8-fix-mtp3-sv $EP $M "$(S 3)"
echo Q1SDONE >> ~/res/status

# ===== queues/vm1_q1t.sh =====
# VM1 after q1n: TPU kernel test for the upstream RPA decode compute-block PR (0.33.0 + rpa.diff in ~/rt/pkg).
until grep -q Q1NDONE ~/res/status; do sleep 30; done
sleep 20; pkill -f "[v]llm serve"; sleep 10
cd ~/rt/t && PYTHONPATH=~/rt/pkg timeout 1200 ~/venv/bin/python -m pytest -q -p no:cacheprovider -W ignore -rA test_rpa_decode_block_sizes.py > ~/res/rpa_pr_test.log 2>&1
echo "rpa-pr-test $(grep -E "passed|failed" ~/res/rpa_pr_test.log | tail -1)" >> ~/res/status
echo Q1TDONE >> ~/res/status

# ===== queues/vm2_q13.sh =====
# VM2 (tpu-v6e-4p): the BF16 rows for the post (VM1 does the INT8 rows and GSM8K).
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
X "$BF" "r256" w4x-bf16-tp4 --tensor-parallel-size 4
X "$BF" "r256 sg" w4x-bf16-tp4-ep-mtp2 $EP $M "${S}2}"
X "$BF" "r256 sg" w4x-bf16-tp4-ep-mtp4 $EP $M "${S}4}"
X "$BF" "r256" w4x-bf16-tp4-ep-mtp3 $EP $M "${S}3}"
X "$BF" "r256" w4x-bf16-dp2-tp2-ep --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
X "$BF" "r256" w4x-bf16-dp4-ep --data-parallel-size 4 --enable-expert-parallel
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep $EP
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep-mtp1 $EP $M "${S}1}"
echo Q17DONE >> ~/res/status

# ===== queues/vm2_q2g.sh =====
# VM2 after the moved VM3 rows: BF16 GSM8K (failed to download on VM1).
until grep -q Q3DONE ~/res/status; do sleep 60; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
X "USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it" "gsm" w4x-bf16-tp4-ep-q --tensor-parallel-size 4 --enable-expert-parallel
echo Q2GDONE >> ~/res/status

# ===== queues/vm2_q2r.sh =====
# VM2: the BF16 4k-input / greedy rows; no done tag, so the keeper keeps the VM for kernel work.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep $EP
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep-mtp1 $EP $M "${S}1}"
echo Q2RROWS >> ~/res/status

# ===== queues/vm3_q3.sh =====
# VM3 (spot v6e-4, tpu-v6e-4q): BF16 layout and long-input rows moved off VM2 to finish sooner.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
X "$BF" "r256" w4x-bf16-dp2-tp2-ep --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
X "$BF" "r256" w4x-bf16-dp4-ep --data-parallel-size 4 --enable-expert-parallel
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep $EP
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep-mtp1 $EP $M "${S}1}"
echo Q3DONE >> ~/res/status

# ===== queues/vm4_q4.sh =====
# VM4 (spot v6e-4, tpu-v6e-4r): INT8 + MTP rows moved off VM1 (requantized FP8 k=4, then the AMD INT8 checkpoint k=2/4).
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp4 $EP $M "${S}4}"
rm -rf ~/.cache/huggingface/hub/models--RedHatAI--gemma-4-26B-A4B-it-FP8-dynamic
X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp2 $EP $M "${S}2}"
X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp4 $EP $M "${S}4}"
echo Q4DONE >> ~/res/status

# ===== queues/vm5_q5.sh =====
# VM5 (flex-start v6e-4, tpu-v6e-4f): MTP rows moved off VM2 (BF16 k=3/4) and VM1 (INT8 k=2).
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X "$BF" "r256 sg" w4x-bf16-tp4-ep-mtp4 $EP $M "${S}4}"
X "$BF" "r256" w4x-bf16-tp4-ep-mtp3 $EP $M "${S}3}"
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
rm -rf ~/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp2 $EP $M "${S}2}"
echo Q5DONE >> ~/res/status
