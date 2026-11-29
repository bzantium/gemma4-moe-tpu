# Flex r after qr4: kernel-only decode timing against KV length and chunk (bench_rpa_decode_len.py) for the PR kernel and
# for ~/ab/prx (the PR plus: chunks fully inside the KV length skip the causal and KV-length masks), the PR tests on prx,
# then prx end to end (r256, lctx). Marker: QR5DONE.
until grep -q QR4DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
mkdir -p ~/ab/prx && tar -xzf ~/ab_prx.tgz -C ~/ab/prx && cp -r ~/ab/pr/tests ~/ab/prx/
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"); (cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prx/ \;)
for v in pr prx; do for l in sliding global; do PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer $l > ~/res/bench_decode_len_${v}_$l.txt 2>&1; done; done
echo "bench_decode_len done" >> ~/res/status
(cd ~/ab/prx && PYTHONPATH=$HOME/ab/prx timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_prx.log 2>&1; echo "pytest_prx $(grep -E 'passed|failed' ~/res/pytest_prx.log | tail -1)" >> ~/res/status)
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prx USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-prx-i8 $EP
echo QR5DONE >> ~/res/status
