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
