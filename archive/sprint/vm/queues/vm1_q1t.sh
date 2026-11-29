# VM1 after q1n: TPU kernel test for the upstream RPA decode compute-block PR (0.33.0 + rpa.diff in ~/rt/pkg).
until grep -q Q1NDONE ~/res/status; do sleep 30; done
sleep 20; pkill -f "[v]llm serve"; sleep 10
cd ~/rt/t && PYTHONPATH=~/rt/pkg timeout 1200 ~/venv/bin/python -m pytest -q -p no:cacheprovider -W ignore -rA test_rpa_decode_block_sizes.py > ~/res/rpa_pr_test.log 2>&1
echo "rpa-pr-test $(grep -E "passed|failed" ~/res/rpa_pr_test.log | tail -1)" >> ~/res/status
echo Q1TDONE >> ~/res/status
