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
