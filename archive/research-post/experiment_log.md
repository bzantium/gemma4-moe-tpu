# Experiment log (TorchTPU sprint 2-2, Gemma 4 26B-A4B MoE serving)

The working log kept during the sprint, as it was at the end. It is not maintained; docs/results.md
has the final numbers.

## Where the data lives

| What | Where |
|---|---|
| Raw `vllm bench serve` JSONs + serve logs, v6e-4 original runs | Cloud Shell `~/pull/res` (summary: `results/v6e-4/summary.tsv`) |
| Raw JSONs, v6e-1 MTP fix runs | Cloud Shell `~/pull1/res` (summary: `results/v6e-1/mtp_vs_base.tsv`) |
| Raw JSONs, v6e-4 warm MTP layout sweep | Cloud Shell `~/pull4/res` (summary: `results/warm_runs.tsv`) |
| Raw JSONs, v6e-8 warm sweep | Cloud Shell `~/pull8/res` (summary: `results/warm_runs.tsv`) |
| Raw JSONs, extra parallel nodes | Cloud Shell `~/pullp8/res`, `~/pullp4/res` |
| Scripts used from Cloud Shell | `archive/sprint/vm/cloudshell/` (copies) and `archive/sprint/vm/` |
| Summariser | `archive/sprint/vm/cloudshell/x.py <dir>` |

The Cloud Shell folders above were later copied into `results/raw/` (see results/README.md).

## Common setup

- vllm-torchtpu 0.33.0, torch 2.13.0+cpu, torch_tpu 0.2.0, jax 0.11.2, libtpu 0.0.50, Python 3.12.
- Model `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`, `--kv-cache-dtype fp8`, `--no-enable-prefix-caching`.
- MTP drafter `google/gemma-4-26B-A4B-it-assistant`.
- `vllm bench serve`, random dataset, 256 input / 128 output tokens, `--ignore-eos`.
- EP needs `USE_MOE_SPARSE_CORE=0`; DP needs `VLLM_ENGINE_READY_TIMEOUT_S=3600`.
- Every server clears `~/.cache/vllm` and `/tmp` and sets `VLLM_DISABLE_COMPILE_CACHE=1`.

## Timeline

### 2026-11-27: v6e-4 original sweep (single pass)
- TP4, TP4+EP, DP2xTP2+EP, DP4+EP, TP4+MTP4, TP4+EP+MTP4 at `--max-model-len 8192`, gmu 0.8 (0.6 for MTP).
- MTP accepted 0 tokens.
- **Superseded:** the single pass included compiles. The warm TP4+EP numbers are 1813/2336 tok/s at c=32/64, against 1061/1900 in the single pass.

### 2026-11-28: MTP root cause and fix
- Cause: `_load_mtp_draft_sharing_head` dropped `model.embed_tokens.weight`, which is the only checkpoint copy of the drafter's tied lm_head.
- Fix: PR https://github.com/vllm-project/vllm-torchtpu/pull/3864 (branch `bzantium:fix/gemma4-mtp-tied-lm-head`).
  - Commits 95039ad (fix) and e67609b (review follow-up).
  - The review bot's should-fix and nits are addressed.
  - Waiting on code-owner review. CI needs the `ready` label.
- The minimal wheel patch used on VMs is `archive/sprint/vm/cloudshell/p.sh`.

### 2026-11-28: v6e-1 MTP vs no MTP (warm pass)
- Server flags: `--max-model-len 2048 --max-num-seqs 8 --gpu-memory-utilization 0.95`.
- Results are in `results/v6e-1/mtp_vs_base.tsv`.
  - Median TPOT: 27-29 ms without MTP, 8-16 ms with it.
  - Acceptance was 40-42%, with mean acceptance length 2.6.
  - p99 TTFT outliers (19 s at c=1, 32 s at c=8) pulled c=8 throughput below the baseline.
- The VM was preempted twice and recreated by `w1.sh`, then deleted.

### 2026-11-28: v6e-4 warm MTP layout sweep (`q9.sh`, VM `tpu-v6e-4`, europe-west4-a, watcher `w4.sh`)

| Run | Status |
|---|---|
| w4-tp4-ep | done: 108 / 741 / 1813 / 2336 tok/s at c=1/8/32/64 (startup 796 s) |
| w4-tp4-ep-mtp4 | done: 227 / 1074 / 1726 / 1943 (startup 1532 s) |
| w4-tp4-mtp4 | done (startup 1426 s): 188 / 847 / 1596 / 1842; without EP, MTP is 12-21% slower than with EP |
| w4-tp4-ep-mtp2 | done: 185 / 1113 / 2107 / 2506 (startup 1231 s). **Beats no-MTP at every concurrency** (+71% / +50% / +16% / +7%); k=4 loses from c=32 |
| w4-dp2-tp2-ep-mtp4 | **failed**: every request refused, as with w8-dp2-tp4-ep-mtp4 (DP + MTP crash) |
| w4-dp4-ep-mtp4 | pending |

- Findings so far:
  - With MTP k=4 on TP4+EP, throughput is 227 vs 108 tok/s at c=1, 1074 vs 741 at c=8, 1726 vs 1813 at c=32 and 1943 vs 2336 at c=64.
  - MTP wins up to c=8 and loses from c=32.

### 2026-11-28: v6e-8 (`q8b.sh`, node `tpu-v6e-8s`, us-east1-d, Spot, won by `sw8.sh` at 03:07 UTC, run by `t8.sh`)
- Queued resources qr8 and qr8f were deleted after the node was won.
- The node sat idle for about 10 minutes because `sw8.sh` killed itself with `pkill -f w8.sh`.

| Run | Status |
|---|---|
| w8-tp8-ep | done: 157 / 1075 / 2492 / 3186 tok/s at c=1/8/32/64 (startup 691 s) |
| w8-tp8-ep-mtp4 | done (startup 1502 s): 349 / 1597 / 1999 / 2267 tok/s at c=1/8/32/64 (vs TP8+EP: 2.2x, +49%, -20%, -29%) |
| w8-dp2-tp4-ep | done (startup 721 s): 77 / 730 / 1886 / 2812; below TP8+EP at every concurrency (c=64: -12%) |
| w8-dp2-tp4-ep-mtp4 | **failed** (startup 1561 s): the server died at the first request with XLA error e0102 in `run_dp_dummy_draft` / `_run_dp_idle_pairing` (DP + MTP dummy-draft path), so every bench request was refused. DP + MTP does not work on this release; the v6e-4 DP+MTP runs are expected to fail the same way |
| w8-tp8 | done (startup 600 s): 112 / 772 / 2080 / 2719; EP adds +40% / +39% / +20% / +17% (TP8+EP) |

### 2026-11-28 ~14:00 KST: stage 2 chained onto both nodes
- v6e-4 (`q10.sh`, appended to the node's `q9.sh`), on TP4+EP+MTP:
  - `num_speculative_tokens` 1 and 3;
  - k=2 with `--max-num-batched-tokens 8192`;
  - k=2 with gmu 0.7;
  - k=2 with BF16 KV (`--kv-cache-dtype auto`).
- v6e-8 (`q10b.sh`, copied as `q10.sh` and appended to the node's `q8b.sh`): TP8+EP+MTP with k=2, 1 and 3.
- The watchers became `w4b.sh` and `t8b.sh`. They wait for `Q10DONE` and then delete the node.
- `mk9.sh` also copies `q10.sh`, so a preempted v6e-4 resumes both stages.

### 2026-11-28 ~14:10 KST: stage 3 chained on v6e-8 (`q11.sh`), covering the planned runs still missing from SPRINT_PLAN.md
- w8-dp4-tp2-ep and w8-dp8-ep, without MTP, because DP+MTP crashes.
- The official recipe baseline, `google/gemma-4-26B-A4B-it` BF16 weights with FP8 KV at TP=8 (w8-bf16-tp8), plus the same with EP (w8-bf16-tp8-ep) and with EP + MTP k=2 (w8-bf16-tp8-ep-mtp2), added at the user's request so the table can go step by step: recipe → FP8 → EP → MTP.
- This also gives the FP8-dynamic vs BF16 weight comparison.
- The watcher is now `t8c.sh`. It waits for `Q11DONE`.

### 2026-11-28 ~14:40 KST: script mistake
- `q10.sh`, `q10b.sh` and `q11.sh` were built with `sed -n 2,5p q9.sh` / `sed -n 1,5p q10.sh`. That range also copied q9's first run line, `R $E w4-tp4-ep ...`.
- On v6e-4 the copied line was harmless, because the run was already done.
- On v6e-8 it tried TP4+EP on the 8-chip node and logged `w4-tp4-ep FAIL_START`, wasting one failed startup.
- Fix: the line was removed from q11 on the node and from the Cloud Shell copies.
- Removing it from the running `q10.sh` with `sed -i` shifts bash's read offset, so the next queued run (w8-tp8-ep-mtp3) may be skipped. It was re-queued at the start of `q11.sh`; `R` skips it if it already ran.
- w8-tp8-ep-mtp2: done (startup 1112 s), draft acceptance 63.9% (n=9). Numbers will be added once its JSON is pulled.

### 2026-11-28 ~15:00 KST: preemption recovery for v6e-8 and extra parallel nodes
- v6e-8 now recreates itself after preemption. `t8d.sh` replaces `t8c.sh`, and on PREEMPTED/TERMINATED/NOT_FOUND it calls `r8.sh`.
  - `r8.sh` sweeps zones and copies the scripts and `~/pull8/res`, so finished runs are skipped.
  - The Cloud Shell `q8b.sh` and `q10b.sh` now chain into `q10.sh` and `q11.sh` too.
- Extra nodes run in parallel via `par.sh`, which takes runs from the end of each queue and marks them done on the main node.
  - `tpu-v6e-8p` gets the three BF16 runs.
  - `tpu-v6e-4p` gets kvbf16, gmu07 and mbt8k.
  - Raw data lands in `~/pullp8/res` and `~/pullp4/res`.
- First zone tried: us-east1-d had no second v6e-8 or v6e-4.

## Result columns

`results/warm_runs.tsv` columns, all from the warm (second) pass:
- `output_tok_s`: output tokens per second;
- `median_ttft`, `p99_ttft`: time to first token;
- `median_tpot`, `p99_tpot`: time per output token;
- `median_itl`: inter-token latency.

All latencies are in ms. Each run sends max(4 x concurrency, 64) prompts per concurrency level.

## Pending

1. Finish both sweeps and add every run to `results/warm_runs.tsv`.
2. Replace the v6e-4 README/blog tables with the warm numbers, and fill the `RESULT: v6e-8` placeholders.
3. Second stage, which the user approved in principle: on the best one or two layouts, compare:
   - `num_speculative_tokens` 1/2/3;
   - `--max-num-batched-tokens` 2048/8192;
   - gmu 0.7;
   - `--max-num-seqs`;
   - BF16 KV.
4. Copy the raw JSONs out of Cloud Shell into `results/`.
5. Wait for the review of PR #3864.

## 2026-11-28 15:45 KST: stage 3 on v6e-4 (q12.sh, run4x.sh)
Deadline confirmed by the user: Nov 30. Chained `bash ~/q12.sh` after q10.sh on the node and in Cloud Shell (mk9.sh copies q12/run4x on recreate).
Watcher swapped: w4b.sh (Q10DONE) killed, w4c.sh waits for Q12DONE before deleting the node.
run4x.sh: one server start per config, presets in K run back to back, each twice (second = warm); `<run>.<preset> warm_line/end_line`
in status give the serve-log range for per-preset MTP acceptance. Result files: `<run>.<preset>.c<C>.json`.
Presets: r256 (original), in4k (4096 in / 128 out, c 1 8 32), sg (ShareGPT, model-default sampling), sgt0 (ShareGPT, temperature 0).
Queue: w4x-tp4-ep, w4x-tp4-ep-mtp1 (in4k sg sgt0); w4x-tp4-ep-mtp1-mbt1k / -mbt8k (in4k, chunked-prefill budget);
w4x-tp4-ep-mtp2 / -mtp4 (sg sgt0); swap to BF16; w4x-bf16-tp4-ep, w4x-bf16-tp4-ep-mtp1 (r256 sg). Q12DONE.
Status at 15:45: w4-tp4-ep-mtp3 done (startup 841 s); mbt8k, gmu07, kvbf16 of q10 still ahead.
2026-11-28 15:57 KST: tpu-v6e-8s preempted mid w8-tp8-ep-mtp1 (c1 done, 246 tok/s); t8d/r8 retrying zones. par.sh got tpu-v6e-4p (READY, running qp4: kvbf16/gmu07/mbt8k, so the main v6e-4 reaches q12 sooner); tpu-v6e-8p CREATING in europe-west4-a.
2026-11-28 16:40 KST: main v6e-4 finished q10 (mbt8k, gmu07 done; kvbf16/gmu07 also by v6e-4p) and started q12 (w4x-tp4-ep, startup 300 s).
v6e-4p was re-running mbt8k redundantly: killed it and started qp4b.sh there (BF16 first, then ShareGPT k=4/k=2, i.e. q12 from the end).
v6e-8: tpu-v6e-8s was recreated in us-east1-d at 07:30 UTC, preempted again at once, and is CREATING again in us-east1-d; tpu-v6e-8p also CREATING there.
2026-11-28 17:05 KST: disk bug. The hub cache on the VMs keeps weights in a shared hub/blobs/, so `rm -rf models--<FP8>` freed nothing;
the BF16 download on v6e-4p died with ENOSPC and vllm serve then loaded a 1-shard partial snapshot (weights in 0.15 s). Stopped it.
Fix (prune.txt): run4x.sh and run4wb.sh now drop blobs no snapshot links to, then `hf download $M` (DL_FAIL in status on failure) before
serving. Installed on tpu-v6e-4, tpu-v6e-4p and Cloud Shell's run4wb.sh (copied to new v6e-8 nodes). qp4b restarted: BF16 complete, serving.
Blog draft ported to bzantium.github.io branch post/torchtpu-moe-serving (not merged).
2026-11-28 17:20 KST: control moved from the browser Cloud Shell tab to local Claude Code (`gcloud ... tpu-vm ssh/scp` and `gcloud cloud-shell ssh/scp` from the laptop). The Cloud Shell watchers (w4c.sh, t8d.sh, r8.sh, par.sh for 8p) keep running there.
- tpu-v6e-4p: every qp4b run hit FAIL_START (`Failed to acquire a TPU device node '/dev/vfio/N' because it is already opened by another process`). This node never produced a valid BF16 number.
  - Cause: the partial-snapshot server stopped at 17:05 left `VLLM::EngineCore` and 4 `VLLM::Worker_TP*_EP*` orphans holding all 4 chips. `pkill -f "[v]llm serve"` only matches the parent, because the children rename themselves.
  - par.sh saw PDONE and deleted the node. The FAIL_START runs were not marked done, so the main v6e-4 q12 still runs them (BF16 x2, ShareGPT k=4/k=2).
- Fix: run4x.sh, run4wb.sh, run4w.sh and run.sh now also `pkill -f "[V]LLM::"`, wait up to 2 min for `/dev/vfio/*` to close, then `pkill -9`. They kill the children again after `kill $P` too.
  - Installed on tpu-v6e-4 with an atomic `mv`, so the running bash keeps its old fd, and in Cloud Shell, so new nodes get the fixed copy.
- Raw data backup: `results/raw/{pull,pull1,pull4,pull8,pullp4}` holds the bench JSONs, bench logs and status files. Serve logs are left out of git. The full tarball, serve logs included, is at `~/torchtpu-raw/` on the laptop.

## 2026-11-28 18:15 KST: watchers moved to the laptop, v6e-8 by flex-start

- Cloud Shell had idled out, stopping w4c.sh (v6e-4 cleanup) and r8.sh/t8d.sh (v6e-8 Spot retries). Cleanup now runs from the laptop.
- v6e-8 Spot never got capacity today. Requested flex-start instead: queued resource `qr-v6e-8s`, us-east5-a, `--max-run-duration=10h`. It reruns the rest of q10b/q11 (tp8-ep-mtp1, mtp3, dp4-tp2-ep, dp8-ep, three BF16 runs) and is deleted at Q11DONE.
- `GPUS_ALL_REGIONS` is still 0, so the Compute Engine flex-start path (`TPU_MODE=flex`) stays blocked; the TPU queued-resource path only needs v6e preemptible quota (16 chips).

## 2026-11-28 18:28 KST: Try it yourself reproduced on a fresh VM

Fresh spot v6e-4 (`tpu-v6e-4t`, us-east1-d), the blog's Try it commands verbatim (TP=4 + EP + MTP k=2). Output tok/s:

| pass | c=1 | c=8 | c=32 | c=64 |
|---|---:|---:|---:|---:|
| first (cold) | 194 | 944 | 1,651 | 2,085 |
| second (warm) | 197 | 1,076 | 1,994 | 2,482 |
| published w4-tp4-ep-mtp2 | 185 | 1,113 | 2,107 | 2,506 |

The warm pass lands within -5%..+6% of the published row; acceptance 60-64%. The cold pass is 16% low at c=64, which is what the "benchmark twice" tip warns about. VM deleted 18:28 by the laptop watcher.

## 2026-11-28 19:50 KST: BF16 weights beat the FP8 checkpoint on v6e-4

Same flags (TP=4 + EP, FP8 KV cache, gmu 0.8, max-model-len 8192, prefix caching off), only the checkpoint differs. Output tok/s, warm pass:

| checkpoint | r256 c=1 | c=8 | c=32 | c=64 | ShareGPT c=1 | c=8 | c=32 | c=64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RedHatAI FP8-dynamic | 108 | 741 | 1,813 | 2,336 | 108 | 607 | 1,336 | 2,025 |
| google BF16 | 152 | 990 | 2,228 | 2,810 | 151 | 777 | 1,693 | 2,369 |

BF16 is +20-41% on random prompts and +17-40% on ShareGPT; TPOT at c=1 is 6 ms vs 9 ms. v6e has no FP8 MXU path, so FP8 weights cost a dequantize step that more than cancels the halved weight bytes (to confirm by profile). The first BF16 download failed on a full disk (leftover blobs + /tmp); cleared and reran. Queued q13.sh: BF16 tp4, tp4-ep-mtp2, tp4-ep-mtp4 after BF16 mtp1.
