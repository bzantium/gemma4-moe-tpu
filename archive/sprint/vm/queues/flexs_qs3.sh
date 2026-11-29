# Flex s after qs1 (replaces qs2): dec4k (256 in / 4,096 out) for main, the PR (#3878) and prw (PR + sliding-window
# start chunk), INT8, same VM; r256 first (warm + short-sequence check). dec8k runs on flex r (qr8). Marker: QS3DONE.
until grep -q QS1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
for v in main pr prw; do rm -rf ~/ab/$v; mkdir -p ~/ab/$v && tar -xzf ~/ab_$v.tgz -C ~/ab/$v && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/$v/ \;); done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4d.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
for v in main pr prw; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" "r256 dec4k" ab-$v-i8-d4 $EP; done
echo QS3DONE >> ~/res/status
