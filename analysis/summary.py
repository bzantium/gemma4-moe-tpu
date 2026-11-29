"""Collect every measured result into docs/results.md (tables between the AUTO markers).

Usage: python analysis/summary.py

Reads results/warm_runs.tsv (random 256 in / 128 out sweeps), results/stage3.tsv (per-preset
runs: r256, in4k, sg, sgt0) and results/mtp_acceptance.tsv. Text outside the markers in
docs/results.md (status, notes) is kept as written.
"""

from __future__ import annotations

import csv
import pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results.md"
BEGIN, END = "<!-- AUTO:BEGIN -->", "<!-- AUTO:END -->"
CONC = ["1", "8", "32", "64"]
PRESETS = {
    "r256": "random 256 in / 128 out",
    "in4k": "random 4,096 in / 128 out",
    "sg": "ShareGPT, model-default sampling",
    "sgt0": "ShareGPT, greedy (temperature 0)",
}


def rows(path):
    lines = [ln for ln in open(path) if not ln.startswith("#") and ln.strip()]
    return list(csv.reader(lines, delimiter="\t"))


def fmt(x):
    try:
        return f"{float(x):,.0f}"
    except ValueError:
        return x or ""


def pivot(table, key_cols, title, note=""):
    out = [f"### {title}", ""]
    if note:
        out += [note, ""]
    out += [
        "| run | " + " | ".join(f"c={c}" for c in CONC) + " | TPOT c=1 (ms) | TPOT c=64 (ms) |",
        "|---|" + "---:|" * (len(CONC) + 2),
    ]
    for k in key_cols:
        d = table[k]
        tok = [fmt(d.get(c, {}).get("tok", "")) for c in CONC]
        out.append(
            f"| {k} | "
            + " | ".join(tok)
            + f" | {d.get('1', {}).get('tpot', '')} | {d.get('64', {}).get('tpot', '')} |"
        )
    return out + [""]


def main():
    out = []

    # Random 256-token sweeps (warm pass).
    warm = defaultdict(dict)
    for r in rows(ROOT / "results" / "warm_runs.tsv"):
        if len(r) < 6 or r[0] == "run":
            continue
        warm[r[0]][r[1]] = {"tok": r[2], "tpot": r[5]}
    for slice_, prefix in (("v6e-4", "w4-"), ("v6e-8", "w8-")):
        keys = sorted(k for k in warm if k.startswith(prefix))
        out += pivot(
            warm,
            keys,
            f"{slice_}: random 256 in / 128 out, FP8 checkpoint",
            "Output tokens/s (warm pass); median time per output token.",
        )

    # Per-preset runs.
    st = defaultdict(lambda: defaultdict(dict))
    acc = {}
    for r in rows(ROOT / "results" / "stage3.tsv"):
        if r[0] == "run":
            continue
        run, preset, c = r[0], r[1], r[2]
        st[preset][run][c] = {"tok": r[3], "tpot": r[6]}
        if len(r) > 9 and r[9]:
            acc[(run, preset)] = (r[8], r[9])
    for preset, label in PRESETS.items():
        if preset not in st:
            continue
        keys = sorted(st[preset])
        out += pivot(
            st[preset],
            keys,
            f"v6e-4: {label}",
            "Output tokens/s (warm pass). Runs named `bf16` use google/gemma-4-26B-A4B-it; "
            "the rest use the FP8 checkpoint.",
        )
    if acc:
        out += [
            "### MTP acceptance by workload (v6e-4)",
            "",
            "| run | workload | mean acceptance length L | draft acceptance |",
            "|---|---|---:|---:|",
        ]
        for (run, preset), (L, a) in sorted(acc.items()):
            out.append(f"| {run} | {preset} | {L} | {float(a):.1f}% |")
        out.append("")

    out += [
        "### MTP acceptance, random 256 in / 128 out",
        "",
        "| run | k | L | draft acceptance |",
        "|---|---:|---:|---:|",
    ]
    for r in rows(ROOT / "results" / "mtp_acceptance.tsv"):
        if r[0] == "run":
            continue
        out.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3] + '%' if r[3] else ''} |")
    out.append("")

    text = OUT.read_text() if OUT.exists() else f"# Results\n\n{BEGIN}\n{END}\n"
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    OUT.write_text(head + BEGIN + "\n\n" + "\n".join(out) + "\n" + END + tail)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
