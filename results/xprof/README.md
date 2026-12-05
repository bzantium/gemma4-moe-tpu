# XProf traces: Gemma 4 26B-A4B on v6e-4 (TP4 + EP)

Traces were captured with `vllm serve --profiler-config.profiler torch` and `vllm bench serve --profile`,
random 256 in / 128 out, at concurrency 1 and 64 (the `prof` preset in `archive/research-post/run_commands.sh`).
Runs: FP8 checkpoint (`fp8`), the same checkpoint requantized to INT8 (`i8`, `_r1` = repeat), BF16 (`bf16`, c=1 only).

- `ANALYSIS.md`: the write-up (step breakdown, where FP8 and INT8 differ, kernel candidates).
- `summary.json`, `categories.tsv`, `kinds_*.tsv`, `md_*.md`: per-run aggregates.
- `ops_*.tsv.gz`: per-op device time, rank 0. `out/*.json.gz`: per-run aggregate dumps.
- Scripts: `analysis/xprof/` (xplane.pb parsers and aggregators).

The raw `xplane.pb` files (about 14 GB) are not in git: `results/prof/` (gitignored) holds them locally
(`vm1/` = the VM's `~/prof`, all ranks; `local/` = the rank-0 copies the analysis used).

Browse them in the XProf UI (trace viewer, op profile, memory, roofline):

```bash
python3 -m venv .venv-xprof && .venv-xprof/bin/pip install xprof==2.24.3   # once
analysis/xprof/view.sh 8791    # then open http://localhost:8791
```

Re-run the aggregates from the raw traces with the parsers in `analysis/xprof/` (`agg2.py`, `group.py`,
`mdtables.py`; `xplane_pb2.py` is generated from `xplane.proto`).
