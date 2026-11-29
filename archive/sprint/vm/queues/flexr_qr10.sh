# Flex r after qr9: rerun the tests on pr / prw / prf with the sliding-window parity case fixed (fresh inputs per call,
# since the kernel donates the KV cache). Marker: QR10DONE.
until grep -q QR9DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
for v in pr prw prf; do cp ~/test_rpa_v4.py ~/ab/$v/tests/kernels/test_rpa_decode_block_sizes.py
  (cd ~/ab/$v && PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_$v.v4.log 2>&1; echo "pytest4_$v $(grep -E 'passed|failed' ~/res/pytest_$v.v4.log | tail -1)" >> ~/res/status); done
echo QR10DONE >> ~/res/status
