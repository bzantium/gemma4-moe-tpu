# Flex r after qr7 (replaces qr8): ~/ab/prf = prw plus a sliding-window fetch start (pages before the first visible compute
# chunk are not copied from HBM). Kernel-only timing (window 1,024), the tests with a new sliding-window parity case on
# pr / prw / prf, then prf end to end (r256, lctx, GSM8K). Marker: QR9DONE.
until grep -q QR7DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
mkdir -p ~/ab/prf && tar -xzf ~/ab_prf.tgz -C ~/ab/prf && cp -r ~/ab/pr/tests ~/ab/prf/ && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prf/ \;)
PYTHONPATH=$HOME/ab/prf timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer sliding --window 1024 > ~/res/bench_decode_len_prf_sliding_w1024.txt 2>&1
echo "bench_decode_len_prf done" >> ~/res/status
for v in pr prw prf; do cp ~/test_rpa_v3.py ~/ab/$v/tests/kernels/test_rpa_decode_block_sizes.py
  (cd ~/ab/$v && PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_$v.v3.log 2>&1; echo "pytest3_$v $(grep -E 'passed|failed' ~/res/pytest_$v.v3.log | tail -1)" >> ~/res/status); done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prf USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx gsm" ab-prf-i8 $EP
echo QR9DONE >> ~/res/status
