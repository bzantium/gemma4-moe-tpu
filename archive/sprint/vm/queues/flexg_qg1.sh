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
