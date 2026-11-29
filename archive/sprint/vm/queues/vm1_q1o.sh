# VM1 after q1n: short MTP k=7 rows with both kernel fixes (the long o1k rows run on the flex VM).
until grep -q Q1NDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
X "$K" "r256 sg" w4k-i8-fix-mtp7 $EP $M '{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":7}'
echo Q1ODONE >> ~/res/status
