# XProf analysis: Gemma-4-26B-A4B on v6e-4 (TP4 + EP), vllm-torchtpu 0.33.0

Captured 2026-11-28, analysed 2026-11-29. Workload: `vllm bench serve` random 256 in / 128 out, `--ignore-eos`, fp8 KV cache, max-model-len 8192. Traces: rank0 xplane for FP8 c=1, FP8 c=64, INT8 c=1, INT8 c=64, BF16 c=1, plus rank1 for INT8 c=1/c=64 (collective skew check).

**BF16 c=64 is missing.** On the VM, the BF16 c=64 benchmark ran (2,458 tok/s output, median TPOT 20.85 ms), but `POST /stop_profile` returned 500 (`No such file or directory: .../w4x-bf16-prof/rank_1/...pt.trace.json.gz`), so no c=64 xplane was written. Only `w4x-bf16-prof/c1/rank_{0..3}` exists. The VM was not touched.

## Method

- XSpace protobufs parsed directly (a minimal `xplane.proto`, compiled with grpcio-tools; `tools/xplane.proto`), because each rank owns one chip and the per-op timeline is needed. Plane `/device:TPU:0`, lines `XLA Modules` (one event per program run) and `XLA Ops` (one event per HLO op; self time = duration minus nested children).
- **Decode cycle** = from the start of one run of the main forward program (the decode bucket program: 16 tokens at c=1, 64 at c=64) to the start of the next forward program, keeping only cycles where the next forward is the same decode program and the period is < 1.3x median (drops prefill/mixed steps). 475-546 cycles at c=1, 241-242 at c=64. Each cycle contains: forward program, `logits_processor forward_mul` (lm_head + logits all-gather + softcap), `sample_from_logits_argmax` (top-k/top-p sampler), and tiny programs.
- Check against the measured throughput: implied decode tok/s = 109 (FP8 c=1, measured 108), 217 (INT8, 214), 155 (BF16, 152). At c=64 the decode-only rate (2,758 FP8 / 3,787 INT8) is above the measured mixed rate (2,336 / 3,142) because prefill/mixed programs take ~19-21% of c=64 device time and are excluded here.
- All numbers are **rank0 device time per decode step**. All-reduce durations on one rank include waiting for the slowest rank (see section 5).
- FLOP/s and GB/s come from XLA's cost model (`flops`, `bytes_accessed` per HLO). For gmm_v2 the cost model counts all 32 local experts' weights, so the "GB/s" is an upper bound unless all experts are hit. Dense weights that XLA prefetches into VMEM (`S(1)` operands, `copy-start/copy-done`) are partly streamed while other ops run, so those dots look faster than HBM allows.
- Categories: by kernel name (gmm_v2, RPA), HLO category (all-reduce/all-gather), and `source` file:line (quantized_matmul util.py for dense linears and their activation-quant fusions, fused_moe_gmm.py + gemma4.py:227-240 router for MoE glue, ragged_paged_attention/rotary/quantization.py for attention glue). The router dot ([T,2816]x[2816,128]) counts as MoE glue.

Model shapes seen in the HLO (per rank): 30 layers = 25 sliding (head_dim 256, qkv 2816->2048, o 1024->2816) + 5 global (head_dim 512, qkv 2816->3072, o 2048->2816); dense MLP gate_up 2816->1056 and down 528->2816; MoE 32 local experts, gmm1 [M,2816]x[32,2816,1536] with fused gelu_tanh, gmm2 [M,768]x[32,768,2816]; lm_head [T,2816]x[2816,65536] per rank, then all-gather to the full 262,144 vocab.

## 1. Decode step breakdown (ms per step and % of the decode cycle)

| Category | FP8 c=1 | INT8 c=1 | BF16 c=1 | FP8 c=64 | INT8 c=64 |
|---|---:|---:|---:|---:|---:|
| MoE expert GEMMs (gmm_v2 x2) | 1.69 ms (18.5%) | 1.60 ms (34.8%) | 3.01 ms (46.5%) | 3.33 ms (14.4%) | 2.27 ms (13.4%) |
| MoE routing/permute/combine glue (incl. router dot, topk) | 0.33 ms (3.6%) | 0.40 ms (8.7%) | 0.35 ms (5.4%) | 0.74 ms (3.2%) | 0.84 ms (5.0%) |
| Dense linears (qkv, o, dense MLP) | 4.55 ms (49.8%) | 0.18 ms (4.0%) | 0.38 ms (5.8%) | 5.19 ms (22.4%) | 0.27 ms (1.6%) |
| Activation-quant fusions (abs-max, clamp/convert) | 0.13 ms (1.4%) | 0.14 ms (3.1%) | 0.00 ms (0.0%) | 0.44 ms (1.9%) | 0.14 ms (0.8%) |
| Attention kernel (RPA v3) | 0.24 ms (2.6%) | 0.24 ms (5.1%) | 0.23 ms (3.6%) | 8.86 ms (38.2%) | 8.86 ms (52.4%) |
| Attention glue (KV write/quant, RoPE, reshapes) | 0.10 ms (1.1%) | 0.12 ms (2.5%) | 0.13 ms (2.0%) | 0.19 ms (0.8%) | 0.24 ms (1.4%) |
| Collectives in forward (all-reduce) | 0.90 ms (9.8%) | 0.81 ms (17.6%) | 1.33 ms (20.6%) | 1.00 ms (4.3%) | 0.98 ms (5.8%) |
| lm_head + logits all-gather + softcap | 0.26 ms (2.9%) | 0.26 ms (5.7%) | 0.26 ms (4.1%) | 0.41 ms (1.8%) | 0.41 ms (2.5%) |
| Sampling (top-k/top-p over 262k vocab) | 0.42 ms (4.6%) | 0.42 ms (9.0%) | 0.42 ms (6.4%) | 2.54 ms (10.9%) | 2.54 ms (15.0%) |
| Other elementwise (norms, residual) | 0.13 ms (1.4%) | 0.18 ms (4.0%) | 0.10 ms (1.6%) | 0.15 ms (0.6%) | 0.14 ms (0.8%) |
| Copies / copy-done waits | 0.12 ms (1.3%) | 0.06 ms (1.4%) | 0.11 ms (1.7%) | 0.05 ms (0.2%) | 0.05 ms (0.3%) |
| Device idle inside forward program | 0.25 ms (2.8%) | 0.12 ms (2.6%) | 0.11 ms (1.6%) | 0.27 ms (1.2%) | 0.11 ms (0.6%) |
| Host gaps between programs | 0.03 ms (0.4%) | 0.07 ms (1.5%) | 0.04 ms (0.6%) | 0.03 ms (0.1%) | 0.04 ms (0.2%) |
| **Decode cycle (device+host)** | **9.14 ms** | **4.61 ms** | **6.46 ms** | **23.21 ms** | **16.90 ms** |
| of which forward program | 8.42 ms | 3.85 ms | 5.73 ms | 20.25 ms | 13.92 ms |
| implied decode tok/s | 109 | 217 | 155 | 2758 | 3787 |

Ops per step (rank0): collectives = 61 all-reduces in the forward (30 tuple all-reduces of two [T,2816] bf16 tensors, the MoE output plus the dense-MLP output, and 31 single [T,2816] all-reduces for o_proj and the embedding), plus 1 all-gather of logits in the lm_head program. No all-to-all (EP has replicated tokens). MoE glue is ~37 small XLA ops per layer (~1,100 per step). Sampling is 171 ops at c=1 and 214 at c=64 (33-pass top-p bisection over 262k vocab).

Device idle inside the forward program is 0.11-0.30 ms and host gaps between programs are 0.03-0.07 ms per step. **The device is busy 97-99% of each decode cycle, so host overhead is not the bottleneck at either load.**

### Per-layer view (INT8, rank0)

| per layer | c=1 | c=64 |
|---|---:|---:|
| gmm1 (gate+up, fused gelu) | 34.9 us | 50.0 us |
| gmm2 (down) | 18.5 us | 25.8 us |
| MoE glue (37 ops) | 13.4 us | 28.0 us |
| RPA decode, sliding (hd256) / global (hd512) | 6.7 / 7.2 us | 291.9 / 306.6 us |
| tuple all-reduce (MoE + dense MLP) | 19.0 us | 22.8 us |
| o_proj all-reduce | 7.7 us | 9.5 us |
| dense linears (4 dots) | 6.1 us | 9.1 us |

## 2. Top 25 kernels / HLO kinds by self time

Grouped by kind: the same op in each of the 30 layers counts as one row, with n/step = occurrences per decode step. "est" rates use XLA's cost model (see Method). Full per-kind and per-op tables: `kinds_<cfg>.tsv`, `ops_<cfg>.tsv`.

#### FP8 c=1 (cycle 9.14 ms)

| # | Kind (category) | Signature (out <- operands) | n/step | avg us | us/step | % cycle | est TFLOP/s | est GB/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `fusion` (dense_linear) | `bf16[16,2048] <- f8e4m3fn[16,2816],f8e4m3fn[2816,2048],f32[2048],f32[16]` | 25 | 54.5 | 1361 | 14.9 | 3.4 | 108 |
| 2 | `fusion` (dense_linear) | `bf16[16,1056] <- f8e4m3fn[16,2816],f8e4m3fn[2816,1056],f32[1056],f32[16]` | 30 | 42.7 | 1280 | 14.0 | 2.2 | 72 |
| 3 | `gmm_v2-g_32-m_128-k_2816-act_gelu_tanh-n_1536-tm` (moe_gmm) | `bf16[128,768] <- s32[32],s32[1],bf16[128,2816],f8e4m3fn[32,2816,1536]` | 30 | 37.6 | 1127 | 12.3 | 29.5 | 3706 |
| 4 | `fusion` (dense_linear) | `bf16[16,2816] <- f8e4m3fn[16,1024],f8e4m3fn[1024,2816],f32[2816],f32[16]` | 25 | 32.2 | 805 | 8.8 | 2.9 | 93 |
| 5 | `all-reduce` (collectives) | `(bf16[16,2816], bf16[16,2816]) <- bf16[16,2816],bf16[16,2816]` | 30 | 22.1 | 663 | 7.3 | 0.0 | 16 |
| 6 | `gmm_v2-g_32-m_128-k_768-act_None-n_2816-tm_128-t` (moe_gmm) | `bf16[128,2816] <- s32[32],s32[1],bf16[128,768],f8e4m3fn[32,768,2816]` | 30 | 18.9 | 566 | 6.2 | 29.3 | 3727 |
| 7 | `fusion` (dense_linear) | `bf16[16,3072] <- f8e4m3fn[16,2816],f8e4m3fn[2816,3072],f32[3072],f32[16]` | 5 | 94.4 | 472 | 5.2 | 2.9 | 93 |
| 8 | `fusion` (dense_linear) | `bf16[16,2816] <- f8e4m3fn[16,528],f8e4m3fn[528,2816],f32[2816],f32[16]` | 30 | 12.1 | 363 | 4.0 | 4.0 | 132 |
| 9 | `fusion` (dense_linear) | `bf16[16,2816] <- f8e4m3fn[16,2048],f8e4m3fn[2048,2816],f32[2816],f32[16]` | 5 | 53.7 | 269 | 2.9 | 3.4 | 110 |
| 10 | `fusion` (lm_head_logits) | `bf16[8,65536] <- bf16[8,2816],bf16[65536,2816]` | 1 | 237.8 | 238 | 2.6 | 12.4 | 1557 |
| 11 | `distributed_all_reduce` (collectives) | `bf16[16,2816] <- bf16[16,2816]` | 31 | 7.6 | 236 | 2.6 | 0.0 | 24 |
| 12 | `fusion` (sampling) | `(u32[8], u32[8]) <- f32[8],bf16[8,262144],bf16[8]` | 31 | 6.5 | 203 | 2.2 | 4.8 | 641 |
| 13 | `RPAd-p_256-bq_1_1-bkv_8192_8192-sw_1024` (attn_kernel) | `(bf16[2,16,1,2,256], f8e4m3fn[14156,256,1,4,256]) custom-call(s32[256] %args_0_.120, s32[8192] ` | 25 | 6.7 | 169 | 1.9 | 0.0 | 0 |
| 14 | `fusion` (sampling) | `bf16[8] <- bf16[8,262144],f32[8]` | 31 | 5.0 | 155 | 1.7 | 1.7 | 837 |
| 15 | `topk` (moe_glue) | `(bf16[16,128], s32[16,128]) <- bf16[16,128],s32[16,128]` | 30 | 2.6 | 79 | 0.9 | 0.0 | 9 |
| 16 | `copy-done` (other_copies) | `f8e4m3fn[2816,1056] <- f8e4m3fn[2816,1056],f8e4m3fn[2816,1056],u32[]` | 30 | 2.4 | 72 | 0.8 | 0.0 | 1234 |
| 17 | `fusion` (other_elementwise) | `f32[16,4] <- bf16[16,8,256]` | 25 | 2.0 | 50 | 0.6 | 0.0 | 16 |
| 18 | `RPAd-p_256-bq_1_1-bkv_8192_8192` (attn_kernel) | `(bf16[1,16,2,2,512], f8e4m3fn[7078,256,1,4,512]) custom-call(s32[256] %args_0_.120, s32[8192] %` | 5 | 7.2 | 36 | 0.4 | 0.0 | 0 |
| 19 | `gather_fusion` (moe_glue) | `bf16[128] <- bf16[128],s32[1024]` | 30 | 1.1 | 33 | 0.4 | 0.0 | 1 |
| 20 | `abs_reduce_fusion` (dense_actquant) | `(bf16[16], f32[16,2,1,2,256]) <- bf16[2,16,1,2,256]` | 25 | 1.3 | 32 | 0.3 | 0.1 | 76 |
| 21 | `gather_fusion` (moe_glue) | `f32[128] <- f32[16,128],s32[128]` | 30 | 1.1 | 32 | 0.3 | 0.0 | 2 |
| 22 | `scatter_custom_fusion` (moe_glue) | `s32[128] <- s32[128],s32[128],s32[]` | 30 | 1.0 | 29 | 0.3 | 0.0 | 0 |
| 23 | `gather_fusion` (moe_glue) | `bf16[128,2816] <- bf16[16,2816],s32[1024]` | 30 | 0.9 | 27 | 0.3 | 0.0 | 1574 |
| 24 | `gather_fusion` (moe_glue) | `bf16[128,2816] <- bf16[128,2816],s32[1024]` | 30 | 0.9 | 26 | 0.3 | 0.0 | 1640 |
| 25 | `RPAm-p_256-bq_8_8-bkv_1024_512-sw_1024` (attn_kernel) | `(bf16[2,16,1,2,256], f8e4m3fn[14156,256,1,4,256]) custom-call(s32[256] %args_0_.120, s32[8192] ` | 25 | 1.1 | 26 | 0.3 | 0.0 | 0 |

#### INT8 c=1 (cycle 4.61 ms)

| # | Kind (category) | Signature (out <- operands) | n/step | avg us | us/step | % cycle | est TFLOP/s | est GB/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `gmm_v2-g_32-m_128-k_2816-act_gelu_tanh-n_1536-tm` (moe_gmm) | `bf16[128,768] <- s32[32],s32[1],bf16[128,2816],s8[32,2816,1536]` | 30 | 34.9 | 1048 | 22.8 | 31.7 | 3985 |
| 2 | `all-reduce` (collectives) | `(bf16[16,2816], bf16[16,2816]) <- bf16[16,2816],bf16[16,2816]` | 30 | 19.0 | 571 | 12.4 | 0.0 | 19 |
| 3 | `gmm_v2-g_32-m_128-k_768-act_None-n_2816-tm_128-t` (moe_gmm) | `bf16[128,2816] <- s32[32],s32[1],bf16[128,768],s8[32,768,2816]` | 30 | 18.5 | 556 | 12.1 | 29.9 | 3796 |
| 4 | `distributed_all_reduce` (collectives) | `bf16[16,2816] <- bf16[16,2816]` | 31 | 7.7 | 238 | 5.2 | 0.0 | 23 |
| 5 | `fusion` (lm_head_logits) | `bf16[8,65536] <- bf16[8,2816],bf16[65536,2816]` | 1 | 237.7 | 238 | 5.2 | 12.4 | 1557 |
| 6 | `fusion` (sampling) | `(u32[8], u32[8]) <- f32[8],bf16[8,262144],bf16[8]` | 31 | 6.5 | 203 | 4.4 | 4.8 | 641 |
| 7 | `RPAd-p_256-bq_1_1-bkv_8192_8192-sw_1024` (attn_kernel) | `(bf16[2,16,1,2,256], f8e4m3fn[14422,256,1,4,256]) custom-call(s32[256] %args_0_.120, s32[8192] ` | 25 | 6.7 | 168 | 3.6 | 0.0 | 0 |
| 8 | `fusion` (sampling) | `bf16[8] <- bf16[8,262144],f32[8]` | 31 | 5.0 | 155 | 3.4 | 1.7 | 837 |
| 9 | `fusion` (other_elementwise) | `f32[16,4] <- bf16[16,8,256]` | 25 | 3.4 | 86 | 1.9 | 0.0 | 10 |
| 10 | `topk` (moe_glue) | `(bf16[16,128], s32[16,128]) <- bf16[16,128],s32[16,128]` | 30 | 2.6 | 79 | 1.7 | 0.0 | 9 |
| 11 | `abs_reduce_fusion` (dense_actquant) | `bf16[16] <- f32[2816],f32[16],bf16[16,2816]` | 59 | 1.3 | 79 | 1.7 | 0.3 | 76 |
| 12 | `fusion` (dense_linear) | `bf16[16,2816] <- s8[16,1024],s8[1024,2816],f32[2816],f32[16]` | 25 | 3.1 | 78 | 1.7 | 15.2 | 958 |
| 13 | `fusion` (moe_glue) | `(bf16[16], bf16[16,128]) <- bf16[128,2816],bf16[16,2816],f32[16],bf16[2816]` | 30 | 2.5 | 74 | 1.6 | 4.9 | 334 |
| 14 | `gather_fusion` (moe_glue) | `bf16[128] <- bf16[128],s32[1024]` | 30 | 1.4 | 41 | 0.9 | 0.0 | 1 |
| 15 | `RPAd-p_256-bq_1_1-bkv_8192_8192` (attn_kernel) | `(bf16[1,16,2,2,512], f8e4m3fn[7211,256,1,4,512]) custom-call(s32[256] %args_0_.120, s32[8192] %` | 5 | 7.2 | 36 | 0.8 | 0.0 | 0 |
| 16 | `gather_fusion` (moe_glue) | `f32[128] <- f32[16,128],s32[128]` | 30 | 1.1 | 33 | 0.7 | 0.0 | 2 |
| 17 | `convert_reduce_fusion` (moe_glue) | `bf16[16,2816] <- bf16[128,2816],pred[16,8],bf16[16,8]` | 30 | 1.1 | 32 | 0.7 | 2.6 | 754 |
| 18 | `copy` (attn_glue) | `bf16[16,2,1,2,256] <- bf16[16,2,1,2,256]` | 25 | 1.2 | 30 | 0.7 | 0.0 | 54 |
| 19 | `fusion` (other_elementwise) | `f32[16] <- bf16[16,2816]` | 90 | 0.3 | 30 | 0.6 | 0.4 | 274 |
| 20 | `fusion` (dense_linear) | `bf16[16,1056] <- s8[16,2816],s8[2816,1056],f32[1056],f32[16]` | 30 | 1.0 | 29 | 0.6 | 50.7 | 3153 |
| 21 | `scatter_custom_fusion` (moe_glue) | `s32[128] <- s32[128],s32[128],s32[]` | 30 | 1.0 | 29 | 0.6 | 0.0 | 0 |
| 22 | `fusion` (dense_linear) | `bf16[16,2048] <- s8[16,2816],s8[2816,2048],f32[2048],f32[16]` | 25 | 1.1 | 28 | 0.6 | 83.9 | 5179 |
| 23 | `gather_fusion` (moe_glue) | `bf16[128,2816] <- bf16[16,2816],s32[1024]` | 30 | 0.9 | 27 | 0.6 | 0.0 | 1574 |
| 24 | `fusion` (dense_linear) | `bf16[16,2816] <- s8[16,2048],s8[2048,2816],f32[2816],f32[16]` | 5 | 5.4 | 27 | 0.6 | 17.6 | 1087 |
| 25 | `gather_fusion` (moe_glue) | `bf16[128,2816] <- bf16[128,2816],s32[1024]` | 30 | 0.9 | 27 | 0.6 | 0.0 | 1623 |

#### BF16 c=1 (cycle 6.46 ms)

| # | Kind (category) | Signature (out <- operands) | n/step | avg us | us/step | % cycle | est TFLOP/s | est GB/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `gmm_v2-g_32-m_128-k_2816-act_gelu_tanh-n_1536-tm` (moe_gmm) | `bf16[128,768] <- s32[32],s32[1],bf16[128,2816],bf16[32,2816,1536]` | 30 | 66.5 | 1996 | 30.9 | 16.6 | 4175 |
| 2 | `all-reduce` (collectives) | `(bf16[16,2816], bf16[16,2816]) <- bf16[16,2816],bf16[16,2816]` | 30 | 36.1 | 1084 | 16.8 | 0.0 | 10 |
| 3 | `gmm_v2-g_32-m_128-k_768-act_None-n_2816-tm_128-t` (moe_gmm) | `bf16[128,2816] <- s32[32],s32[1],bf16[128,768],bf16[32,768,2816]` | 30 | 33.7 | 1011 | 15.7 | 16.4 | 4136 |
| 4 | `distributed_all_reduce` (collectives) | `bf16[16,2816] <- bf16[16,2816]` | 31 | 7.9 | 246 | 3.8 | 0.0 | 23 |
| 5 | `fusion` (lm_head_logits) | `bf16[8,65536] <- bf16[8,2816],bf16[65536,2816]` | 1 | 237.5 | 238 | 3.7 | 12.4 | 1559 |
| 6 | `fusion` (sampling) | `(u32[8], u32[8]) <- f32[8],bf16[8,262144],bf16[8]` | 31 | 6.5 | 203 | 3.1 | 4.8 | 641 |
| 7 | `RPAd-p_256-bq_1_1-bkv_8192_8192-sw_1024` (attn_kernel) | `(bf16[2,16,1,2,256], f8e4m3fn[9574,256,1,4,256]) custom-call(s32[256] %args_0_.120, s32[8192] %` | 25 | 6.7 | 167 | 2.6 | 0.0 | 0 |
| 8 | `fusion` (sampling) | `bf16[8] <- bf16[8,262144],f32[8]` | 31 | 5.0 | 155 | 2.4 | 1.7 | 837 |
| 9 | `fusion` (dense_linear) | `bf16[16,2816] <- bf16[16,1024],bf16[1024,2816]` | 25 | 5.4 | 134 | 2.1 | 17.2 | 1099 |
| 10 | `topk` (moe_glue) | `(bf16[16,128], s32[16,128]) <- bf16[16,128],s32[16,128]` | 30 | 2.6 | 79 | 1.2 | 0.0 | 9 |
| 11 | `copy-done` (other_copies) | `bf16[528,2816] <- bf16[528,2816],bf16[528,2816],u32[]` | 30 | 2.5 | 76 | 1.2 | 0.0 | 1170 |
| 12 | `fusion` (dense_linear) | `bf16[16,3072] <- bf16[2816,3072],bf16[16,2816],f32[2816],f32[16]` | 5 | 13.8 | 69 | 1.1 | 20.1 | 1273 |
| 13 | `fusion` (dense_linear) | `bf16[16,1056] <- bf16[2816,1056],bf16[16,2816],f32[2816],f32[16]` | 30 | 1.8 | 55 | 0.8 | 51.9 | 3314 |
| 14 | `fusion` (dense_linear) | `bf16[16,2816] <- bf16[16,2048],bf16[2048,2816]` | 5 | 9.4 | 47 | 0.7 | 19.6 | 1244 |
| 15 | `fusion` (dense_linear) | `bf16[16,2048] <- bf16[2816,2048],bf16[16,2816],f32[2816],f32[16]` | 24 | 1.9 | 44 | 0.7 | 99.9 | 6326 |
| 16 | `RPAd-p_256-bq_1_1-bkv_8192_8192` (attn_kernel) | `(bf16[1,16,2,2,512], f8e4m3fn[4787,256,1,4,512]) custom-call(s32[256] %args_0_.120, s32[8192] %` | 5 | 7.1 | 36 | 0.6 | 0.0 | 0 |
| 17 | `gather_fusion` (moe_glue) | `bf16[128] <- bf16[128],s32[1024]` | 30 | 1.1 | 34 | 0.5 | 0.0 | 1 |
| 18 | `gather_fusion` (moe_glue) | `f32[128] <- f32[16,128],s32[128]` | 30 | 1.1 | 33 | 0.5 | 0.0 | 2 |
| 19 | `convert_reduce_fusion` (moe_glue) | `bf16[16,2816] <- bf16[128,2816],pred[16,8],bf16[16,8]` | 30 | 1.0 | 29 | 0.5 | 2.9 | 838 |
| 20 | `scatter_custom_fusion` (moe_glue) | `s32[128] <- s32[128],s32[128],s32[]` | 30 | 0.9 | 28 | 0.4 | 0.0 | 1 |
| 21 | `gather_fusion` (moe_glue) | `bf16[128,2816] <- bf16[16,2816],s32[1024]` | 30 | 0.9 | 27 | 0.4 | 0.0 | 1575 |
| 22 | `fusion` (other_elementwise) | `f32[16] <- bf16[16,2816]` | 90 | 0.3 | 27 | 0.4 | 0.5 | 298 |
| 23 | `gather_fusion` (moe_glue) | `bf16[128,2816] <- bf16[128,2816],s32[1024]` | 30 | 0.9 | 27 | 0.4 | 0.0 | 1632 |
| 24 | `RPAm-p_256-bq_8_8-bkv_1024_512-sw_1024` (attn_kernel) | `(bf16[2,16,1,2,256], f8e4m3fn[9574,256,1,4,256]) custom-call(s32[256] %args_0_.120, s32[8192] %` | 25 | 1.0 | 26 | 0.4 | 0.0 | 0 |
| 25 | `clamp_convert_fusion` (attn_glue) | `f8e4m3fn[16,2,256] <- bf16[16,2,128],bf16[16,2,128]` | 25 | 1.0 | 25 | 0.4 | 0.1 | 25 |

#### FP8 c=64 (cycle 23.21 ms)

| # | Kind (category) | Signature (out <- operands) | n/step | avg us | us/step | % cycle | est TFLOP/s | est GB/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `RPAd-p_256-bq_1_1-bkv_8192_8192-sw_1024` (attn_kernel) | `(bf16[2,64,1,2,256], f8e4m3fn[14156,256,1,4,256]) custom-call(s32[256] %args_0_.120, s32[8192] ` | 25 | 291.7 | 7293 | 31.4 | 0.0 | 0 |
| 2 | `gmm_v2-g_32-m_512-k_2816-act_gelu_tanh-n_1536-tm` (moe_gmm) | `bf16[512,768] <- s32[32],s32[1],bf16[512,2816],f8e4m3fn[32,2816,1536]` | 30 | 74.5 | 2235 | 9.6 | 59.5 | 1891 |
| 3 | `RPAd-p_256-bq_1_1-bkv_8192_8192` (attn_kernel) | `(bf16[1,64,2,2,512], f8e4m3fn[7078,256,1,4,512]) custom-call(s32[256] %args_0_.120, s32[8192] %` | 5 | 306.2 | 1531 | 6.6 | 0.0 | 0 |
| 4 | `fusion` (dense_linear) | `bf16[64,2048] <- f8e4m3fn[64,2816],f8e4m3fn[2816,2048],f32[2048],f32[64]` | 25 | 56.6 | 1414 | 6.1 | 13.1 | 110 |
| 5 | `fusion` (dense_linear) | `bf16[64,1056] <- f8e4m3fn[64,2816],f8e4m3fn[2816,1056],f32[1056],f32[64]` | 30 | 45.7 | 1371 | 5.9 | 8.3 | 72 |
| 6 | `fusion` (sampling) | `bf16[64] <- bf16[64,262144],f32[64]` | 31 | 38.9 | 1205 | 5.2 | 1.7 | 863 |
| 7 | `fusion` (dense_linear) | `bf16[64,2816] <- f8e4m3fn[64,1024],f8e4m3fn[1024,2816],f32[2816],f32[64]` | 25 | 45.8 | 1145 | 4.9 | 8.1 | 72 |
| 8 | `gmm_v2-g_32-m_512-k_768-act_None-n_2816-tm_512-t` (moe_gmm) | `bf16[512,2816] <- s32[32],s32[1],bf16[512,768],f8e4m3fn[32,768,2816]` | 30 | 36.6 | 1098 | 4.7 | 60.5 | 1990 |
| 9 | `fusion` (sampling) | `(u32[64], u32[64]) <- f32[64],bf16[64,262144],bf16[64]` | 31 | 32.9 | 1018 | 4.4 | 7.7 | 1021 |
| 10 | `all-reduce` (collectives) | `(bf16[64,2816], bf16[64,2816]) <- bf16[64,2816],bf16[64,2816]` | 30 | 23.5 | 706 | 3.0 | 0.0 | 61 |
| 11 | `fusion` (dense_linear) | `bf16[64,3072] <- f8e4m3fn[64,2816],f8e4m3fn[2816,3072],f32[3072],f32[64]` | 5 | 105.0 | 525 | 2.3 | 10.6 | 88 |
| 12 | `fusion` (dense_linear) | `bf16[64,2816] <- f8e4m3fn[64,528],f8e4m3fn[528,2816],f32[2816],f32[64]` | 30 | 12.3 | 369 | 1.6 | 15.5 | 154 |
| 13 | `fusion` (dense_linear) | `bf16[64,2816] <- f8e4m3fn[64,2048],f8e4m3fn[2048,2816],f32[2816],f32[64]` | 5 | 73.2 | 366 | 1.6 | 10.1 | 86 |
| 14 | `distributed_all_reduce` (collectives) | `bf16[64,2816] <- bf16[64,2816]` | 31 | 9.6 | 299 | 1.3 | 0.0 | 75 |
| 15 | `fusion` (lm_head_logits) | `bf16[64,65536] <- bf16[64,2816],bf16[65536,2816]` | 1 | 237.8 | 238 | 1.0 | 99.3 | 1589 |
| 16 | `abs_reduce_fusion` (dense_actquant) | `bf16[64] <- f32[2816],f32[64],bf16[64,2816]` | 59 | 3.1 | 182 | 0.8 | 0.5 | 120 |
| 17 | `distributed_all_gather_into_tensor` (lm_head_logits) | `bf16[256,65536] <- bf16[64,65536]` | 1 | 137.3 | 137 | 0.6 | 0.0 | 306 |
| 18 | `iota_reduce_fusion` (sampling) | `(bf16[64], u32[64], u32[64]) <- f32[64,262144],bf16[64,262144],bf16[64,262144],f32[64]` | 1 | 120.0 | 120 | 0.5 | 6.0 | 1118 |
| 19 | `convert_reduce_fusion` (moe_glue) | `bf16[64,2816] <- bf16[512,2816],pred[64,8],bf16[64,8]` | 30 | 3.5 | 105 | 0.5 | 3.2 | 929 |
| 20 | `gather_fusion` (moe_glue) | `bf16[512] <- bf16[128],s32[1024]` | 30 | 3.4 | 101 | 0.4 | 0.0 | 1 |
| 21 | `gather_fusion` (moe_glue) | `f32[512] <- f32[64,128],s32[512]` | 30 | 3.3 | 99 | 0.4 | 0.0 | 2 |
| 22 | `gather_fusion` (moe_glue) | `bf16[512,2816] <- bf16[64,2816],s32[1024]` | 30 | 3.1 | 94 | 0.4 | 0.0 | 1834 |
| 23 | `gather_fusion` (moe_glue) | `bf16[512,2816] <- bf16[512,2816],s32[1024]` | 30 | 2.9 | 87 | 0.4 | 0.0 | 1985 |
| 24 | `topk` (moe_glue) | `(bf16[64,128], s32[64,128]) <- bf16[64,128],s32[64,128]` | 30 | 2.7 | 81 | 0.3 | 0.0 | 36 |
| 25 | `scatter_custom_fusion` (moe_glue) | `s32[512] <- s32[512],s32[512],s32[]` | 30 | 2.5 | 76 | 0.3 | 0.0 | 1 |

#### INT8 c=64 (cycle 16.90 ms)

| # | Kind (category) | Signature (out <- operands) | n/step | avg us | us/step | % cycle | est TFLOP/s | est GB/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `RPAd-p_256-bq_1_1-bkv_8192_8192-sw_1024` (attn_kernel) | `(bf16[2,64,1,2,256], f8e4m3fn[14422,256,1,4,256]) custom-call(s32[256] %args_0_.120, s32[8192] ` | 25 | 291.9 | 7297 | 43.2 | 0.0 | 0 |
| 2 | `RPAd-p_256-bq_1_1-bkv_8192_8192` (attn_kernel) | `(bf16[1,64,2,2,512], f8e4m3fn[7211,256,1,4,512]) custom-call(s32[256] %args_0_.120, s32[8192] %` | 5 | 306.6 | 1533 | 9.1 | 0.0 | 0 |
| 3 | `gmm_v2-g_32-m_512-k_2816-act_gelu_tanh-n_1536-tm` (moe_gmm) | `bf16[512,768] <- s32[32],s32[1],bf16[512,2816],s8[32,2816,1536]` | 30 | 50.0 | 1499 | 8.9 | 88.7 | 2819 |
| 4 | `fusion` (sampling) | `bf16[64] <- bf16[64,262144],f32[64]` | 31 | 38.9 | 1205 | 7.1 | 1.7 | 863 |
| 5 | `fusion` (sampling) | `(u32[64], u32[64]) <- f32[64],bf16[64,262144],bf16[64]` | 31 | 32.9 | 1018 | 6.0 | 7.7 | 1021 |
| 6 | `gmm_v2-g_32-m_512-k_768-act_None-n_2816-tm_512-t` (moe_gmm) | `bf16[512,2816] <- s32[32],s32[1],bf16[512,768],s8[32,768,2816]` | 30 | 25.8 | 774 | 4.6 | 85.9 | 2825 |
| 7 | `all-reduce` (collectives) | `(bf16[64,2816], bf16[64,2816]) <- bf16[64,2816],bf16[64,2816]` | 30 | 22.8 | 685 | 4.0 | 0.0 | 63 |
| 8 | `distributed_all_reduce` (collectives) | `bf16[64,2816] <- bf16[64,2816]` | 31 | 9.5 | 295 | 1.7 | 0.0 | 76 |
| 9 | `fusion` (lm_head_logits) | `bf16[64,65536] <- bf16[64,2816],bf16[65536,2816]` | 1 | 237.8 | 238 | 1.4 | 99.3 | 1589 |
| 10 | `gather_fusion` (moe_glue) | `bf16[512] <- bf16[128],s32[1024]` | 30 | 6.5 | 194 | 1.1 | 0.0 | 1 |
| 11 | `distributed_all_gather_into_tensor` (lm_head_logits) | `bf16[256,65536] <- bf16[64,65536]` | 1 | 137.3 | 137 | 0.8 | 0.0 | 306 |
| 12 | `iota_reduce_fusion` (sampling) | `(bf16[64], u32[64], u32[64]) <- f32[64,262144],bf16[64,262144],bf16[64,262144],f32[64]` | 1 | 119.8 | 120 | 0.7 | 6.0 | 1120 |
| 13 | `convert_reduce_fusion` (moe_glue) | `bf16[64,2816] <- bf16[512,2816],pred[64,8],bf16[64,8]` | 30 | 3.5 | 106 | 0.6 | 3.2 | 922 |
| 14 | `fusion` (dense_linear) | `bf16[64,2048] <- s8[64,2816],s8[2816,2048],f32[2048],f32[64]` | 25 | 4.2 | 105 | 0.6 | 91.0 | 1484 |
| 15 | `gather_fusion` (moe_glue) | `f32[512] <- f32[64,128],s32[512]` | 30 | 3.3 | 100 | 0.6 | 0.0 | 2 |
| 16 | `gather_fusion` (moe_glue) | `bf16[512,2816] <- bf16[512,2816],s32[1024]` | 30 | 3.0 | 89 | 0.5 | 0.0 | 1945 |
| 17 | `fusion` (dense_linear) | `bf16[64,2816] <- s8[64,1024],s8[1024,2816],f32[2816],f32[64]` | 25 | 3.4 | 86 | 0.5 | 55.5 | 964 |
| 18 | `gather_fusion` (moe_glue) | `bf16[512,2816] <- bf16[64,2816],s32[1024]` | 30 | 2.8 | 85 | 0.5 | 0.0 | 2034 |
| 19 | `topk` (moe_glue) | `(bf16[64,128], s32[64,128]) <- bf16[64,128],s32[64,128]` | 30 | 2.7 | 81 | 0.5 | 0.0 | 36 |
| 20 | `scatter_custom_fusion` (moe_glue) | `s32[512] <- s32[512],s32[512],s32[]` | 30 | 2.6 | 77 | 0.5 | 0.0 | 1 |
| 21 | `copy` (attn_glue) | `f8e4m3fn[64,2,512] <- f8e4m3fn[64,2,512]` | 25 | 2.1 | 53 | 0.3 | 0.0 | 62 |
| 22 | `bitcast-convert_add_fusion` (sampling) | `f32[64,262144] <- u32[64,262144]` | 1 | 42.9 | 43 | 0.2 | 1.6 | 3131 |
| 23 | `fusion` (sampling) | `(bf16[64], bf16[64,262144]) <- f32[64],f32[64],f32[64],pred[64]` | 1 | 39.3 | 39 | 0.2 | 7.3 | 1708 |
| 24 | `round-nearest-even_convert_fusion` (dense_actquant) | `s8[64,2816] <- f32[2816],f32[64],bf16[64,2816],bf16[64]` | 60 | 0.7 | 39 | 0.2 | 3.0 | 844 |
| 25 | `fusion` (sampling) | `(u32[64], u32[64]) <- bf16[64,262144],bf16[64]` | 1 | 36.3 | 36 | 0.2 | 6.9 | 923 |

## 3. FP8 vs INT8 vs BF16: what explains the speed differences

Per-step deltas (rank0, ms), from `categories.tsv`:

| Category | FP8 - INT8, c=1 | BF16 - INT8, c=1 | FP8 - INT8, c=64 |
|---|---:|---:|---:|
| Dense linears | **+4.37** | +0.19 | **+4.92** |
| Activation-quant fusions | -0.02 | -0.14 | +0.30 |
| MoE gmm_v2 | +0.09 | **+1.40** | **+1.06** |
| MoE glue | -0.08 | -0.05 | -0.10 |
| Collectives | +0.09 | **+0.52** | +0.03 |
| Attention, lm_head, sampling | 0.00 | 0.00 | -0.06 |
| Other + idle | +0.08 | -0.08 | +0.16 |
| **Total** | **+4.53** (9.14 vs 4.61) | **+1.85** (6.46 vs 4.61) | **+6.31** (23.21 vs 16.90) |

- **FP8 vs INT8: almost all of it is the dense fp8 x fp8 path.** At c=1 the dense dots take 4.55 ms in FP8 against 0.18 ms in INT8, which is 96% of FP8's extra 4.53 ms. Each `dot_general(f8e4m3fn[16,K], f8e4m3fn[K,N])` fusion runs at **72-132 GB/s effective** (2-4 TFLOP/s): qkv 2816->2048 takes 54.5 us in FP8 and 1.1 us in INT8 (5.8 MB of weights; v6e has no fp8 MXU path). About 422 MB of dense weights per rank stream at an effective ~93 GB/s, 5.7% of HBM peak. At c=64 the dense path is 78% of the gap (+4.92 ms). The other 17% (+1.06 ms) is gmm_v2 in W8A16 mode: bf16 lhs with an fp8 rhs upconverted on the VPU every tile. At M=512 that runs gmm1 at 74.5 us against INT8's 50.0 us. At c=1 (M=128) FP8 and INT8 gmm are the same within 6%, so the upconvert is hidden behind HBM there.
- **BF16 vs INT8 at c=1: MoE weight bytes.** BF16 gmm1/gmm2 take 66.5/33.7 us against INT8's 34.9/18.5 us, a ratio of 1.9x for 2x the bytes. The gmm kernels are HBM-bandwidth-bound at c=1. The +0.52 ms of collectives is wait time: the tuple all-reduce after the MoE grows from 19.0 us (INT8) to 36.1 us (BF16), while the o_proj all-reduce stays at 7.7-7.9 us. A longer MoE gives a larger absolute EP imbalance between ranks, and the next all-reduce absorbs it. BF16 dense dots are 0.19 ms slower than INT8 (2x bytes, partly hidden by VMEM prefetch). INT8 also pays 0.14 ms of activation-quant fusions that BF16 does not have.
- INT8 c=1 vs BF16 c=1 measured 214 vs 152 tok/s (+41%). The trace gives 217 vs 155: 1.40 ms comes from expert bytes and 0.5 ms from the knock-on skew.

## 4. Headroom per candidate (INT8 is the baseline)

INT8 baseline per decode step: **4.61 ms at c=1, 16.90 ms at c=64**.

| Candidate | What the trace shows | c=1 headroom | c=64 headroom |
|---|---|---:|---:|
| **(5a) RPA v3 decode block size** (new) | Decode RPA uses `bq_1_1-bkv_8192_8192`, so the compute block `bkv_csz` = 8192 tokens (= max-model-len, `get_default_block_sizes` case 5/6 DECODE). The kernel loops `cdiv(kv_len, bkv_csz)` = 1 time and computes QK^T, softmax and PV on an 8192-row tile, with fp8->bf16 upconverts, even though kv_len <= 384. Cost is linear in sequences: **4.56 us per sequence per layer** (291.9 us for 64 seqs, 6.7 us for 1). The KV read is ~384 KB per sequence per layer, so 64 seqs need ~15 us per layer at HBM peak. **Attention is 8.86 ms = 52% of the INT8 c=64 step.** | ~0.1-0.15 ms (2-3%) | **~5-7.5 ms (30-45%)**, assuming ~0.6-2 us per sequence after the fix |
| (0a) `TPU_MOE_SKIP_PADDED_TOKENS=1` | At c=1 the decode bucket is 16 tokens: 1 real token and 15 padding tokens. All 16 are routed, so M=128 rows reach gmm_v2 (`fused_moe_gmm.py:363` keeps padding rows unless this flag is set). INT8 gmm1 at 34.9 us is ~57 MB at 1.64 TB/s, about 13 of 32 local experts (BF16 gives the same, 12.6 experts). One real token needs ~2 experts per rank. | **up to ~1.0-1.3 ms (22-28%)** of the 1.60 ms gmm + 0.40 ms glue; needs measurement | small (bucket mostly real tokens) |
| (0b) Sampler: `TPU_SAMPLER_TOPK_CANDIDATES>0` (or `TPU_GREEDY_TOP_TOKENS` for greedy runs) | The bench samples with top-k/top-p, which runs `topp_mask`: a 33-step bisection, each step a full reduce over [B,262144] (31 x (6.5+5.0) us at c=1, 31 x (38.9+32.9) us at c=64), plus argmax/gumbel passes. The logits all-gather [64,65536]->[256,65536] takes 137 us at c=64 (19 us at c=1). | ~0.35 ms (8%) of 0.42 ms | **~2.2 ms (13%)** of 2.54 + 0.14 ms |
| (3) Collectives | 61 all-reduces per step. o_proj all-reduce = 7.7 us at c=1 / 9.5 us at c=64 for 90-360 KB (latency-bound). Tuple all-reduce = 19.0 / 22.8 us on rank0, but min(rank0, rank1) per instance is 13.4 / 19.3 us. So **≥ 0.17 ms (c=1) / 0.10 ms (c=64) is EP-imbalance wait**, not transfer. (a) Summing the MoE and dense-MLP outputs before one all-reduce halves those bytes. (b) A Pallas one-shot all-reduce attacks the ~7-8 us latency floor x 61. | ~0.25-0.45 ms (5-10%) of 0.81 ms | ~0.3-0.4 ms (2%) of 0.98 ms |
| (2) Small-batch fused MoE (v6e, INT8, gelu) | Glue = 0.40 ms (8.7%) at c=1 and 0.84 ms (5.0%) at c=64. That is ~37 XLA ops per layer: router dot 2.5 us, topk sort 2.6 us, one-hot/gather/scatter 1.0-1.4 us each, combine 1.1 us. Plus 2 gmm launches. A fused kernel removes most glue and the gmm1->gmm2 HBM round trip. **After (0a)** the c=1 gmm part is small, so the gain is mostly the glue. | ~0.3-0.4 ms (7-9%) on top of (0a); more if done instead of (0a) | ~0.5-0.8 ms (3-5%) |
| (1) gmm_v2 tile tuning | gmm time tracks bytes at c=1 (BF16/INT8 = 1.9x), so it is bandwidth-bound there. At c=64 the heuristic picks `tm_512` (= the whole M, one m-tile per expert visit) with whole-expert tk/tn. The INT8 cost model gives 2.8 TB/s if all 32 experts are touched. So either ≤ ~19 experts per rank are hit, or the kernel is at roofline. Expert group sizes are needed to settle it (microbench). | ≤ 0.1 ms (~2%) | ~0.2-0.7 ms (1-4%) of 2.27 ms |
| (4) Pallas INT8 dense matmul | INT8 dense dots = 0.18 ms + act-quant fusions 0.14 ms. ~422 MB of int8 dense weights per rank gives a 0.26 ms HBM floor, partly overlapped through VMEM prefetch. Only the act-quant part is removable. | ≤ 0.14 ms (3%) | ≤ 0.14 ms (1%) |
| (5b) 704->768 expert padding | ~8% of expert bytes on a bandwidth-bound gmm | ~0.13 ms (3%) | ~0.18 ms (1%) |
| (5c) int8 lm_head (`QUANTIZE_ON_LOAD_PREFIXES=lm_head`) | lm_head dot = 237.7 us at 1.56 TB/s (95% of HBM peak, 369 MB bf16 per rank) | ~0.12 ms (2.6%) | ~0.12 ms (0.7%) |
| FP8 checkpoint path | dense fp8 x fp8 = 4.55 / 5.19 ms. Already solved by INT8 requant. If FP8 is kept, `TPU_FP8_LINEAR_W8A16_MAX_ROWS` avoids the fp8 x fp8 dot | (FP8: ~4.4 ms) | (FP8: ~4.9 ms) |

### Recommendation

- **c=64: fix the RPA v3 decode block size first (candidate 5a, new).**
  - Why: attention is 52% of the INT8 c=64 step (8.86 ms). The kernel is ~20x off its KV-bandwidth floor because `bkv_csz` = max-model-len = 8192, so every 384-token decode sequence is computed as an 8192-token masked tile.
  - The fix is a few lines in `kernels/ragged_paged_attention/v3/kernel.py:get_default_block_sizes` (v6e DECODE: `bkv_csz` 256-1024, bkv_sz near 1024-2048), or a capped `d_block_sizes` through `attention_interface.py`. A no-code check: rerun with `--max-model-len 1024`. The kernel name should change to `bkv_1024_1024`, and the per-sequence cost should drop about 8x.
  - Second at c=64: the sampler knob (0b), worth ~2.2 ms (13%).
- **c=1: `TPU_MOE_SKIP_PADDED_TOKENS=1` (0a), then collectives (3) or the sampler (0b).**
  - (0a): gmm_v2 streams ~13 experts per rank per layer for one real token, because the 15 padding rows in the 16-token bucket are routed. Up to ~1.0-1.3 ms (22-28%) is available, and it costs only a flag. Verify that the gmm1 time per layer drops from 35 us toward ~5-10 us and that GSM8K is unchanged.
  - (3) collectives: 0.81 ms = 17.6% of the step, of which ≥ 0.17 ms is EP-skew wait. Summing before the all-reduce plus a one-shot Pallas all-reduce could give ~0.25-0.45 ms.
  - (0b) sampler: ~0.35 ms.
- **The small fused MoE kernel (2)** is worth doing only after (0a) is measured. Its ceiling is the 0.40 ms of glue (8.7%) at c=1. **gmm tile tuning (1) and the Pallas INT8 dense kernel (4)** show ≤ 2-4% headroom in these traces.

## 5. Collective skew check (INT8, rank0 vs rank1)

| | c=1 rank0 | c=1 rank1 | c=64 rank0 | c=64 rank1 |
|---|---:|---:|---:|---:|
| gmm_v2 total (ms/step) | 1.604 | 1.610 | 2.272 | 2.268 |
| all-reduce total (ms/step) | 0.809 | 0.806 | 0.980 | 0.983 |
| sum over instances of min(r0, r1) all-reduce | 0.640 | | 0.873 | |
| tuple all-reduce avg, min of both ranks | 13.4 us | | 19.3 us | |
| o_proj all-reduce avg, min of both ranks | 7.68 us | | 9.48 us | |
| per-instance gmm difference, mean of abs(r0 - r1) | 5.5 us | | 3.6 us | |

The totals match across ranks, but each layer's gmm time differs by ~4-6 us between ranks (EP load imbalance), and the tuple all-reduce after the MoE absorbs that difference. With all 4 ranks the true transfer cost would be lower still. The two-rank minimum is an upper bound.

## 6. Caveats

- One profiling window per config (~4.5 s at c=1, ~6-7 s at c=64). The profiler did not distort it: the trace-implied tok/s matches the unprofiled numbers within 2%.
- Expert counts at c=1 are inferred from bytes/time at HBM peak (1.638 TB/s, from the trace's device stats). The trace has no group sizes. Treat the 22-28% figure for (0a) as a ceiling to verify, not a measurement.
- The RPA estimate assumes per-sequence cost falls to 0.6-2 us once the compute block is near kv_len. The range is wide on purpose, and a `--max-model-len 1024` run settles it.
- At c=64, prefill/mixed programs (`RPAm-...bq_32_32-bkv_1024_512`, ~51-69 ms each, 16 per window) are ~20% of device time and are excluded from the decode table.

## Files

- `categories.tsv`: per config x category: ms/step, %, ops/step.
- `kinds_<cfg>.tsv`: per op kind (layers merged): category, kind, signature, source, n/step, us/step, % of cycle, avg us, est TFLOP/s, est GB/s.
- `ops_<cfg>.tsv`: every HLO instance in the decode cycle (program, tf_op, source, flops, bytes, truncated HLO text).
- `summary.json`: per-config cycle, category totals, idle/host gaps, top 40 kinds. `out/<cfg>.json`: raw aggregation, including per-program times.
- `tools/`: `xplane.proto` / `xplane_pb2.py`, `agg2.py` (cycle aggregation), `report.py` (categories + TSVs), `skew.py`, `mdtables.py`.
- `data/`: the downloaded xplanes (fp8_c1, fp8_c64, i8_c1, i8_c64, bf16_c1 rank0; i8_c1_r1, i8_c64_r1), 2.7 GB.
