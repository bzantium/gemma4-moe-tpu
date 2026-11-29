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
