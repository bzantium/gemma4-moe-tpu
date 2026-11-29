# Flex r after qr3: the PR with a 1,024- and a 2,048-token decode chunk (_DECODE_BKV_CSZ), random 256/128 and long
# context. With 512, long-context decode came out 1-5% slower than main; a wider chunk may keep the short-sequence gain. Marker: QR4DONE.
until grep -q QR3DONE ~/res/status; do sleep 30; done
for c in 1024 2048; do rm -rf ~/ab/pr$c; cp -r ~/ab/pr ~/ab/pr$c; sed -i "s/^_DECODE_BKV_CSZ = 512$/_DECODE_BKV_CSZ = $c/" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py
  grep -q "^_DECODE_BKV_CSZ = $c$" ~/ab/pr$c/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py && echo "pr$c csz ok" >> ~/res/status; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4r.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
I8="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
for c in 1024 2048; do X "FAST_START=1 PYTHONPATH=$HOME/ab/pr$c USE_MOE_SPARSE_CORE=0 $I8" "r256 lctx" ab-pr$c-i8 $EP; done
echo QR4DONE >> ~/res/status
