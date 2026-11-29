# Flex r: #3878 on current main, before (main) and after (PR), no other patches. Marker: QR1DONE.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
BF="MODEL=google/gemma-4-26B-A4B-it"
PF='--profiler-config.profiler torch --profiler-config.ignore_frontend true --profiler-config.torch_profiler_dir'
(cd ~/ab/pr && PYTHONPATH=$HOME/ab/pr timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_pr.log 2>&1; echo "pytest $(tail -1 ~/res/pytest_pr.log)" >> ~/res/status)
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx gsm" ab-$v-i8 $EP; done
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $BF" "r256 gsm" ab-$v-bf16 $EP; done
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" prof ab-$v-i8-prof $EP $PF $HOME/prof/ab-$v-i8-prof; done
echo QR1DONE >> ~/res/status
