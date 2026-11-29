# Spot k after qk1: how the verify-step kernel time scales with the number of sequences, and whether the
# decode block fix changes the one-token reference. Marker: QK3DONE.
until grep -q QK1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; : > ~/res/bench_verify2.log
for env in "" "TPU_RPA_DECODE_BLOCKS=8192,512"; do for n in 16 64 128; do
  echo "env=[$env]" >> ~/res/bench_verify2.log
  env $env PYTHONPATH=$HOME/kp/pkg timeout 900 ~/venv/bin/python ~/bench_rpa_verify.py --layer sliding --kv-len 384 --seqs $n --variants mixed,static,decode1 2>&1 | grep -v -i warning >> ~/res/bench_verify2.log
done; done
echo QK3DONE >> ~/res/status
