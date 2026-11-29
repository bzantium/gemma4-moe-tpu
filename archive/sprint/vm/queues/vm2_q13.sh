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
