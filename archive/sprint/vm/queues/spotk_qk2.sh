# Spot k after qk1: the verify-step kernel microbenchmark (fixed: K/V in the cache dtype). Marker: QK2DONE.
until grep -q QK1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; : > ~/res/bench_verify.log
for args in "--layer sliding --kv-len 384" "--layer global --kv-len 384" "--layer sliding --kv-len 1024" "--layer sliding --kv-len 384 --k 1"; do
  PYTHONPATH=$HOME/kp/pkg timeout 900 ~/venv/bin/python ~/bench_rpa_verify.py $args 2>&1 | grep -v -i warning >> ~/res/bench_verify.log; echo >> ~/res/bench_verify.log; done
echo QK2DONE >> ~/res/status
