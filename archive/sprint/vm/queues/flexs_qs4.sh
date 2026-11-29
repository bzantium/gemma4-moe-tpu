# Flex s after qs3: dec4k for prf (prw plus the sliding-window fetch start), same VM as main / pr / prw. Marker: QS4DONE.
until grep -q QS3DONE ~/res/status; do sleep 30; done
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
rm -rf ~/ab/prf; mkdir -p ~/ab/prf && tar -xzf ~/ab_prf.tgz -C ~/ab/prf && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prf/ \;)
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4d.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prf USE_MOE_SPARSE_CORE=0 $I8" "r256 dec4k" ab-prf-i8-d4 $EP
echo QS4DONE >> ~/res/status
