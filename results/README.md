# Results

Every number in [docs/results.md](../docs/results.md) and the blog comes from a file here.

## Summary tables

| File | What |
|---|---|
| `stage3.tsv` | v6e-4 and v6e-8 runs from the weight-format and kernel stages (`w4x`, `w8x`, `w4k`): throughput, TTFT, TPOT and MTP acceptance per preset and concurrency |
| `final_sharegpt.tsv` | the final configuration without MTP and with MTP k=3 / k=7, ShareGPT twice on one VM |
| `rpa_ab.tsv` | vllm-torchtpu main against #3878 at each step, short, long-prompt and long-output runs |
| `warm_runs.tsv` | the first v6e-4 and v6e-8 layout sweeps (FP8 checkpoint), warm pass |
| `mtp_acceptance.tsv` | MTP acceptance by workload |
| `run_details.tsv` | startup time, KV cache size and memory setting per run |
| `v6e-1/`, `v6e-4/` | the earliest runs, before the warm-pass method |
| `kernels/` | kernel-only benchmarks of the RPA verify pass |
| `xprof/` | decode-step profiles, aggregated by op category (see its README) |

Rebuild a stage TSV from raw files with `python analysis/stage3.py results/raw/<dir>/res [PREFIX ...]`.

## Run names

A run name lists what changed from the defaults (TP=4 + EP, FP8 KV cache, `--max-model-len 8192`):

| Token | Meaning |
|---|---|
| `w4`, `w8` | v6e-4, v6e-8; `w4x` / `w8x` weight-format stage, `w4k` kernel stage |
| `tp4`, `ep`, `dp2` | tensor, expert, data parallel size |
| `bf16`, `i8`, `int8moe`, `int8all`, `fp8w8a16` | weights: BF16, INT8 requantized at load (experts only, all layers), FP8 checkpoint as W8A16 |
| `i8ckpt`, `i8native`, `i8pr2` | the AMD W8A8 INT8 checkpoint, loaded through the patch or the PR |
| `mtpN` | MTP with N draft tokens |
| `rpaAxB` | decode attention with fetch block A and compute block B; `fix` is 8192x512 |
| `skippad`, `topk128`, `best` | padded-token skip, top-k candidate sampler, both with `fix` |
| `sv` | static verify pass for MTP |
| `ab-main`, `ab-pr`, `ab-prw`, `ab-prf`, `ab-prx` | #3878 A/B: main, 512-token blocks, + window compute start, + window fetch start, mask-only variant |
| `s-best` | the final configuration on one VM |

Other suffixes (`-h`, `-o`, `-n`, `-f`, `b`) mark reruns with one flag changed. The exact flags of
every run are in [archive/research-post/run_commands.sh](../archive/research-post/run_commands.sh): search for the run name.

## Raw data (`raw/`)

Each folder is one download of a VM's `~/res`: `vllm bench serve` JSONs (`<run>.<preset>.c<C>.json`),
server logs, GSM8K results and `status`. A later download of the same VM includes the earlier files.

| Folder | Slice | Runs |
|---|---|---|
| `01-v6e4-layouts-cold` | v6e-4 | first layout sweep, single cold pass |
| `02-v6e1-mtp-fix` | v6e-1 | MTP before and after the drafter head fix |
| `03-v6e4-layouts-warm` | v6e-4 | layouts and MTP draft lengths, FP8 checkpoint, warm pass |
| `04-v6e8-layouts-warm` | v6e-8 | the same on v6e-8 |
| `05-v6e4-mtp-memory` | v6e-4 | MTP memory settings |
| `06-v6e4-int8` | v6e-4 | weight formats (`w4x`) |
| `07-v6e8-int8` | v6e-8 | INT8 layouts (`w8x`) |
| `08-v6e4-kernel-fix` | v6e-4 | everything from that VM, including the first `w4k` runs |
| `09-v6e4-kernel-fix-mtp` | v6e-4 | block-size splits, MTP after the kernel fix |
| `10-v6e4-final` .. `12-v6e4-final-mtp7` | v6e-4 | the final configuration, random prompts, 1,024-token outputs, MTP |
| `13-v6e4-rpa-ab` | v6e-4 | #3878 A/B, kernel-only timings, test logs |
| `14-v6e4-final-sharegpt` | v6e-4 | final ShareGPT table; `res/tryit` is the blog's "Try it" block run as written |
| `15-v6e4-rpa-long-output` | v6e-4 | #3878 A/B with 4,096-token outputs |
