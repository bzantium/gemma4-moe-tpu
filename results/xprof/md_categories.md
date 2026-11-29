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
