# v6e-1 MTP fix queue: patch the drafter head loading, then MTP (patched) and the no-spec baseline.
R(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run1.sh "${@:2}"; }
~/venv/bin/python ~/patch_mtp_head.py >> ~/res/status 2>&1
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R Q=1 v1-mtp4-fix --speculative-config "$SP"
R Q=1 v1-base
echo QUEUE1_DONE >> ~/res/status
