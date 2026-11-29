# Flex r after qr1, replacing qr2-qr5 (same steps, kernel work first): kernel-only decode timing for the PR and prx
# (interior chunks skip the masks), tests on both, prx end to end, the 1,024/2,048-chunk PR variants, then MTP k=3 on
# main and the PR (drafter's capped KV block path). Marker: QR6DONE.
until grep -q QR1DONE ~/res/status; do sleep 30; done
pkill -f "[v]llm serve"; sleep 10; pkill -f "[V]LLM::"; sleep 10
SP=$(~/venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
mkdir -p ~/ab/prx && tar -xzf ~/ab_prx.tgz -C ~/ab/prx && cp ~/test_rpa_v2.py ~/ab/pr/tests/kernels/test_rpa_decode_block_sizes.py && cp -r ~/ab/pr/tests ~/ab/prx/
(cd $SP && find vllm_torchtpu -name "*.so" -exec cp --parents {} ~/ab/prx/ \;)
for v in pr prx; do for l in sliding global; do PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python ~/bench_rpa_decode_len.py --layer $l > ~/res/bench_decode_len_${v}_$l.txt 2>&1; done; done
echo "bench_decode_len done" >> ~/res/status
for v in pr prx; do (cd ~/ab/$v && PYTHONPATH=$HOME/ab/$v timeout 1800 ~/venv/bin/python -m pytest -q tests/kernels/test_rpa_decode_block_sizes.py > ~/res/pytest_$v.v2.log 2>&1; echo "pytest_$v $(grep -E 'passed|failed' ~/res/pytest_$v.v2.log | tail -1)" >> ~/res/status); done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
X "FAST_START=1 PYTHONPATH=$HOME/ab/prx USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-prx-i8 $EP
for c in 1024 2048; do rm -rf ~/ab/pr$c; cp -r ~/ab/pr ~/ab/pr$c; sed -i "s/^_DECODE_BKV_CSZ = 512$/_DECODE_BKV_CSZ = $c/" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py
  grep -q "^_DECODE_BKV_CSZ = $c$" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py && X "FAST_START=1 PYTHONPATH=$HOME/ab/pr$c USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-pr$c-i8 $EP; done
for v in main pr; do sed -i 's/any(key in name for key in shared_keys)$/any(key in name for key in shared_keys if key != "embed_tokens")/' ~/ab/$v/vllm_torchtpu/spec_decode/eagle3.py; done
G=$SP/vllm/model_executor/models/gemma4_mtp.py; grep -q '"model.embed_tokens.": "lm_head."' $G || sed -i 's/"pre_projection.": "model.pre_projection.",/&\n            "model.embed_tokens.": "lm_head.",/' $G
~/venv/bin/hf download google/gemma-4-26B-A4B-it-assistant >/dev/null 2>&1
SPC='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":3}'
for v in main pr; do X "FAST_START=1 PYTHONPATH=$HOME/ab/$v USE_MOE_SPARSE_CORE=0 $I8" r256 ab-$v-i8-mtp3 $EP --gpu-memory-utilization 0.6 --speculative-config "$SPC"; done
echo QR6DONE >> ~/res/status
