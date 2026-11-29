# VM2 after the moved VM3 rows: BF16 GSM8K (failed to download on VM1).
until grep -q Q3DONE ~/res/status; do sleep 60; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
X "USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it" "gsm" w4x-bf16-tp4-ep-q --tensor-parallel-size 4 --enable-expert-parallel
echo Q2GDONE >> ~/res/status
