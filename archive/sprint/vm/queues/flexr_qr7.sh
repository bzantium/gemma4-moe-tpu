# Flex r after qr6: ~/ab/prw = the PR plus a sliding-window start chunk (decode skips compute chunks no query can see).
# Kernel-only timing with the Gemma 4 sliding window (1,024) for one-chunk / PR / prw, the PR tests on prw, then prw end
# to end with GSM8K. Marker: QR7DONE.
until grep -q QR6DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
mkdir -p ~/ab/prw && tar -xzf ~/ab_prw.tgz -C ~/ab/prw && cp -r ~/ab/pr/tests ~/ab/prw/ && (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prw/ \;)
for v in pr prw; do PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer sliding --window 1024 > ~/res/bench_decode_len_${v}_sliding_w1024.txt 2>&1; done
echo "bench_decode_len_w done" >> ~/res/status
(cd ~/ab/prw && PYTHONPATH=$HOME/ab/prw timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_prw.log 2>&1; echo "pytest_prw $(grep -E 'passed|failed' ~/res/pytest_prw.log | tail -1)" >> ~/res/status)
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prw USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx gsm" ab-prw-i8 $EP
echo QR7DONE >> ~/res/status
