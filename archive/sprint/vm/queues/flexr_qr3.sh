# Flex r after qr2: rerun the PR's tests with the fp8 parity check fixed (~/test_rpa_v2.py). Marker: QR3DONE.
until grep -q QR2DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
cp ~/test_rpa_v2.py ~/ab/pr/tests/kernels/test_rpa_decode_block_sizes.py
(cd ~/ab/pr && PYTHONPATH=$HOME/ab/pr timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_pr2.log 2>&1; echo "pytest2 $(grep -E 'passed|failed' ~/res/pytest_pr2.log | tail -1)" >> ~/res/status)
echo QR3DONE >> ~/res/status
