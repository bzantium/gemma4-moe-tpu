"""Summarise stage-3 runs (run4x.sh): per-preset throughput/latency and per-preset MTP acceptance.

Usage: python analysis/stage3.py RES_DIR [RUN_PREFIX ...] > results/stage3.tsv

RUN_PREFIX defaults to the stage-3 runs (w4x w8x w4k w8k); e.g. `ab` for the RPA A/B runs.

RES_DIR holds `<run>.<preset>.c<C>.json`, `<run>.serve.log` and `status` with
`<run>.<preset> warm_line N` / `<run>.<preset> end_line N` markers. Acceptance is averaged over the
SpecDecoding log lines between the warm-pass start and the preset's end, so each preset gets its own L.
"""

import glob
import json
import os
import re
import sys

res = sys.argv[1]
marks = {}
for line in open(os.path.join(res, "status")):
    p = line.split()
    if len(p) == 3 and p[1] in ("warm_line", "end_line"):
        marks.setdefault(p[0], {})[p[1]] = int(p[2])

L_RE = re.compile(r"Mean acceptance length: ([0-9.]+)")
A_RE = re.compile(r"Avg Draft acceptance rate: ([0-9.]+)")


def acceptance(run, preset):
    m = marks.get(f"{run}.{preset}", {})
    log = os.path.join(res, f"{run}.serve.log")
    if "warm_line" not in m or not os.path.exists(log):
        return "", ""
    lines = open(log, errors="replace").read().splitlines()[m["warm_line"] : m.get("end_line")]
    ls = [float(x) for ln in lines for x in L_RE.findall(ln)]
    acc = [float(x) for ln in lines for x in A_RE.findall(ln)]

    def mean(v):
        return f"{sum(v) / len(v):.2f}" if v else ""

    return mean(ls), mean(acc)


print(
    "run\tpreset\tconcurrency\toutput_tok_s\tmedian_ttft\tp99_ttft\tmedian_tpot\tp99_tpot\tmean_acceptance_length\tdraft_acceptance_pct"
)
prefixes = sys.argv[2:] or ["w4x", "w8x", "w4k", "w8k"]
for f in sorted(sum((glob.glob(os.path.join(res, p + "-*.c*.json")) for p in prefixes), [])):
    name = os.path.basename(f)[:-5]
    m = re.match(r"(.+)\.([a-z0-9]+)\.c(\d+)$", name)
    if not m:
        continue
    run, preset, c = m.groups()
    d = json.load(open(f))
    L, acc = acceptance(run, preset)
    vals = [
        round(d[k])
        for k in (
            "output_throughput",
            "median_ttft_ms",
            "p99_ttft_ms",
            "median_tpot_ms",
            "p99_tpot_ms",
        )
    ]
    print("\t".join([run, preset, c, *map(str, vals), L, acc]))
