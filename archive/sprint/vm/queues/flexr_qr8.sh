# Flex r after qr7: dec8k (256 in / 7,680 out, c=1/8/32) for main, the PR and prw, INT8, same VM; r256 first (warm).
# dec4k runs on flex s (qs3). Marker: QR8DONE.
until grep -q QR7DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4d.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
for v in main pr prw; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" "r256 dec8k" ab-$v-i8-d8 $EP; done
echo QR8DONE >> ~/res/status
