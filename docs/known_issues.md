# Known issues

Problems I hit serving Gemma 4 26B-A4B with vllm-torchtpu 0.33.0 on TPU v6e, with the workaround
I used. Fixed items link the pull request.

| Issue | Workaround | Status |
|---|---|---|
| EP fails at startup on v6e in the SparseCore MoE path | `USE_MOE_SPARSE_CORE=0` | open |
| The Gemma 4 MTP drafter accepts no tokens | `patches/patch_mtp_head.sh` | [#3864](https://github.com/vllm-project/vllm-torchtpu/pull/3864) |
| W8A8 INT8 compressed-tensors checkpoints do not load | `patches/patch_int8_ckpt.py` | [#3871](https://github.com/vllm-project/vllm-torchtpu/pull/3871), [#3872](https://github.com/vllm-project/vllm-torchtpu/pull/3872) |
| v6e decode attention computes short sequences as 8,192-token blocks | `patches/rpa_decode_blocks_patch.py` | [#3878](https://github.com/vllm-project/vllm-torchtpu/pull/3878) |
| DP and MTP together crash at the first request | do not combine them | open |
| A restart recompiles every graph | `--num-gpu-blocks-override` | open |
| MTP runs out of HBM at the default memory utilization | `--gpu-memory-utilization 0.6` | open |
| The boot disk fills up over many server starts | clear `~/.cache/vllm` and `/tmp` between runs | n/a |

## EP fails at startup on v6e in the SparseCore MoE path

With `--enable-expert-parallel` (TP=4 + EP, DP=4 + EP or DP=2 x TP=2 + EP), every worker fails while
compiling the MoE layer:

```
vllm_torchtpu/kernels/sparse_core/ragged_gather_reduce_v2/config.py, line 171, in num_row_partitions
AssertionError: num_row_partitions=16 must be <= num_simd_lanes=8
```

`RAGGED_GATHER_REDUCE_VERSION=v3` also fails. `USE_MOE_SPARSE_CORE=0` selects the TensorCore MoE
path, which starts, and TP=4 + EP is then faster than TP=4 at every load.

## The Gemma 4 MTP drafter accepts no tokens

The server reports a mean acceptance length of 1.00, even on "count from 1 to 300". vLLM-TorchTPU
gives the drafter the target's embedding and skips every checkpoint tensor named `embed_tokens`. The
Gemma 4 drafter keeps its own LM head, tied to its own embedding, and its checkpoint stores that head
only as `model.embed_tokens.weight`, so the head was never loaded. #3864 loads it into the head;
acceptance on ShareGPT is then 77-93%.

## DP and MTP together crash at the first request

With DP=2 and `--speculative-config`, the server starts and then dies at the first request with XLA
error e0102 in `run_dp_dummy_draft` / `_run_dp_idle_pairing`, on v6e-4 and v6e-8. DP layouts also
need `VLLM_ENGINE_READY_TIMEOUT_S=3600`: the 600 s default expires while the replicas compile.

## A restart recompiles every graph

The compile cache key includes the KV block count, and without `--num-gpu-blocks-override` that
count comes from free HBM measured at startup. Two restarts with identical flags can measure a
slightly different count, miss the whole cache and compile again. On a v6e-1
(`--max-model-len 2048`):

| Run | Graphs compiled | Time to ready |
|---|---:|---:|
| First start, measured blocks | 9 | 925 s |
| Restart, measured blocks | 8 | 860 s |
| First start, `--num-gpu-blocks-override 900` | 8 | 860 s |
| Restart, `--num-gpu-blocks-override 900` | 0 | 285 s |

## MTP runs out of HBM at the default memory utilization

On a v6e-4 with MTP, `--gpu-memory-utilization 0.9` and `0.8` failed with
`RuntimeProgramAllocationFailure`; `0.6` works.

## The boot disk fills up over many server starts

Across many configurations `~/.cache/vllm` grew to 55 GB and `/tmp` to 16 GB, and the 97 GB boot disk
filled. Servers then died before writing a log line, and later sshd stopped accepting logins. Clear
both between runs, or set `VLLM_DISABLE_COMPILE_CACHE=1` when the compile cache is not needed.
