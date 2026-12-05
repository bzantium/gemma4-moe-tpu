# v6e-4 run log (2026-11-27, europe-west4-a Spot)

| run | outcome | cause / note |
|---|---|---|
| tp4-ep (default SparseCore MoE) | fails at startup | `ragged_gather_reduce_v2`: `num_row_partitions=16 must be <= num_simd_lanes=8` on v6e |
| tp4-ep-v3 (`RAGGED_GATHER_REDUCE_VERSION=v3`) | fails at startup | worker exception in the compiled MoE graph |
| tp4-ep-nosc (`USE_MOE_SPARSE_CORE=0`) | ok | EP works once the SparseCore MoE path is off |
| tp4 | ok | |
| tp4-mtp4 at util 0.9 / 0.8 | fails at startup | HBM: sampler needed 1 GiB (0.9), drafter path needed 4 GiB with 1.7 GiB free (0.8) |
| first VM | lost | boot disk (97 GB) filled with `~/.cache/vllm` (55 GB) and `/tmp` compile output; sshd stopped accepting logins, VM recreated |
| tp4-mtp4 at util 0.6 | ok, but slower than tp4 | server SpecDecoding metrics: mean acceptance length 1.00, 0 accepted tokens on the random-token workload |
| tp4-ep-nosc vs tp4 | EP faster | +22% output tok/s at c1, +20% at c8, +8% at c32, +10% at c64 |
| dp4-ep-nosc, dp2-tp2-ep-nosc | fail at startup | engine-ready timeout (600 s default) while 4 / 2 engines compile; retried with VLLM_ENGINE_READY_TIMEOUT_S=3600 |
| tp4-ep-mtp4 at util 0.6 (SparseCore off) | ok, slower than tp4-ep-nosc | 0 accepted draft tokens again; a greedy "count from 1 to 300" probe returned correct text ("6, 7, 8, ...") with acceptance still 0, so the MTP drafter path, not the workload, is the problem on this stack |
