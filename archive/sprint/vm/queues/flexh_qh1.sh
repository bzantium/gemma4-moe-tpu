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
