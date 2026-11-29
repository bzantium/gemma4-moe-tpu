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
