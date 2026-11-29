"""Figures for the blog post "The Bottleneck Wasn't the Experts" (https://bzantium.github.io/posts/gemma4-moe-tpu/).

Usage: python analysis/plots.py   (writes docs/figures/<name>.png and <name>-dark.png)

Theme, type and mark rules are in analysis/plot_style.py. Data figures read results/stage3.tsv
and results/warm_runs.tsv; the three explainer diagrams are drawn from the numbers in their captions.
"""

from __future__ import annotations

import os
import subprocess
import sys

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from plot_style import (
    AQUA,
    AXIS,
    BLUE,
    GRAY,
    GRID,
    INK,
    INK2,
    NUMF,
    ORANGE,
    TY,
    bar,
    bar_width_data,
    footer,
    header,
    line,
    load_stage3,
    load_warm,
    matplotlib,
    plt,
    save,
    series,
    set_conc_xaxis,
    style_axes,
)


# ---------------------------------------------------------------- data figures
def fig_journey(runs, s3):
    """Output tokens/s at 64 requests after each step (horizontal bars, top to bottom)."""
    steps = [
        ("Stock: FP8 checkpoint", series(runs, "w4-tp4-ep")[-1], GRAY),
        ("INT8 weights (#3871, #3872)", series(s3, "w4x-i8native-tp4-ep.r256")[-1], BLUE),
        ("Attention decode block fix", series(s3, "w4k-i8-rpa8192x512.r256")[-1], BLUE),
    ]
    final = series(s3, "w4k-i8-best-h.r256")[-1] if "w4k-i8-best-h.r256" in s3 else None
    if final:
        steps.append(("Skip padded tokens, exact top-k sampler", final, BLUE))
    fig, ax = plt.subplots(figsize=(8, 3.9))
    fig.subplots_adjust(left=0.34, right=0.90, top=0.76, bottom=0.04)
    header(
        fig,
        f"From 2,336 to {steps[-1][1]:,.0f} tokens/s on the same four chips",
        "v6e-4, TP=4 + EP, output tokens/s at 64 concurrent requests, 256-token prompts, 128 output tokens",
    )
    n = len(steps)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, max(v for _, v, _ in steps) * 1.12)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_xticks([])
    ax.set_yticks(range(n), [s for s, _, _ in steps], color=INK, fontsize=9.5)
    fig.canvas.draw()
    inv = ax.transData.inverted()
    h = abs(inv.transform((0, 0))[1] - inv.transform((0, 22))[1])
    for i, (_, v, c) in enumerate(steps):
        ax.add_patch(
            matplotlib.patches.FancyBboxPatch(
                (0, i - h / 2),
                v,
                h,
                boxstyle="round,pad=0,rounding_size=0",
                color=c,
                lw=0,
                zorder=3,
            )
        )
        gain = "" if i == 0 else f"  {v / steps[0][1]:.1f}x"
        ax.annotate(
            f"{v:,.0f}{gain}",
            (v, i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9.5,
            color=INK,
            fontfamily=NUMF,
        )
    save(fig, "journey_v6e4")


def fig_attention_fix(s3):
    """Stock vs fixed RPA decode blocks, INT8 and BF16."""
    panels = [
        ("INT8 (W8A8)", "w4k-i8-base.r256", "w4k-i8-rpa8192x512.r256"),
        ("BF16", "w4x-bf16-tp4-ep.r256", "w4k-bf16-rpa.r256"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.90, top=0.78, bottom=0.17, wspace=0.28)
    header(
        fig,
        "Computing decode attention in 512-token blocks",
        "v6e-4, TP=4 + EP, output tokens/s, 256-token prompts, 128 output tokens, max-model-len 8,192",
    )
    for ax, (title, stock, fixed) in zip(axes, panels):
        style_axes(ax, "Output tokens/s" if ax is axes[0] else None)
        ax.set_title(title, color=INK2, fontsize=10, weight="normal")
        set_conc_xaxis(ax)
        ax.set_ylim(0, 5600)
        a, b = series(s3, stock), series(s3, fixed)
        line(ax, a, GRAY, "Stock kernel", f"{a[-1]:,.0f}")
        line(ax, b, BLUE, "Fixed", f"{b[-1]:,.0f}  +{100 * (b[-1] / a[-1] - 1):.0f}%", z=5)
        if ax is axes[0]:
            ax.legend(loc="upper left", handlelength=1.4)
    footer(
        fig,
        "Stock: one compute block as long as max-model-len. Fixed: 8,192-token fetch block, 512-token compute blocks. GSM8K 96.21% -> 96.29% (INT8).",
    )
    save(fig, "attention_fix_v6e4")


def fig_mtp_after_fix(s3):
    """MTP k=1 against no MTP on the same kernel: stock kernel vs fixed kernel."""
    pairs = [
        ("Stock kernel", "w4x-int8all-tp4-ep.r256", "w4x-int8all-tp4-ep-mtp1.r256", GRAY),
        ("Fixed kernel", "w4k-i8-rpa8192x512.r256", "w4k-i8-rpa-mtp1.r256", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.80, bottom=0.17)
    header(
        fig,
        "After the fix, MTP only pays off at low load",
        "v6e-4, TP=4 + EP, INT8, random 256-token prompts, 128 output tokens. Change in output tokens/s from\nMTP k=1, against no MTP on the same kernel",
    )
    style_axes(ax, "Change vs no MTP")
    set_conc_xaxis(ax)
    ax.set_ylim(-32, 32)
    ax.axhline(0, color=AXIS, lw=1, zorder=2)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    )
    w, gap = bar_width_data(ax, 22), bar_width_data(ax, 2)
    pcts = [
        [100 * (vv / bb - 1) for bb, vv in zip(series(s3, base), series(s3, mtp))]
        for _, base, mtp, _ in pairs
    ]
    for j, (lab, base, mtp, color) in enumerate(pairs):
        off = (j - 0.5) * (w + gap)
        for i, pct in enumerate(pcts[j]):
            other = pcts[1 - j][i]
            close = pct > 0 and other > 0 and abs(pct - other) < 6
            dx = (-3 if j == 0 else 3) if close else 0
            bar(ax, i + off, pct, w, color)
            ax.annotate(
                f"{pct:+.0f}%",
                (i + off, pct),
                xytext=(dx, 4 if pct > 0 else -4),
                textcoords="offset points",
                ha="center" if not close else ("right" if j == 0 else "left"),
                va="bottom" if pct > 0 else "top",
                fontsize=8,
                color=INK,
            )
    handles = [
        Line2D([], [], marker="s", ls="", color=c, markersize=8, label=lab)
        for lab, _, _, c in pairs
    ]
    ax.legend(handles=handles, loc="lower left", handletextpad=0.3)
    footer(
        fig,
        "A verify step sends k + 1 tokens per sequence through the kernel's mixed path, which already used 512-token compute blocks.",
    )
    save(fig, "mtp_after_fix_v6e4")


def fig_final(s3):
    """ShareGPT speedup over the stock setup, no MTP vs MTP k=3 vs k=7 (mean of two passes)."""
    import csv

    from plot_style import ROOT

    fin = {}
    with open(ROOT / "results" / "final_sharegpt.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            fin.setdefault(r["run"], {}).setdefault(int(r["concurrency"]), []).append(
                float(r["output_tok_s"])
            )
    conc = (1, 8, 32, 64)
    stock = series(s3, "w4x-tp4-ep.sg")
    rows = [
        ("No MTP", "s-best", AQUA),
        ("MTP k=3", "s-best-mtp3", ORANGE),
        ("MTP k=7", "s-best-mtp7", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.78, bottom=0.17)
    header(
        fig,
        "5.2x the stock setup at one request, 2.6x at 64",
        "v6e-4, TP=4 + EP, ShareGPT. Output tokens/s against the stock FP8 setup (1x); all three use INT8 and the fixes",
    )
    style_axes(ax, "Speedup over stock")
    set_conc_xaxis(ax)
    ax.set_ylim(0, 6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}x"))
    ax.axhline(1, color=AXIS, lw=1, zorder=2)
    w, gap = bar_width_data(ax, 26), bar_width_data(ax, 8)
    for j, (lab, run, color) in enumerate(rows):
        off = (j - 1) * (w + gap)
        for i, c in enumerate(conc):
            v = sum(fin[run][c]) / len(fin[run][c]) / stock[i]
            bar(ax, i + off, v, w, color)
            ax.annotate(
                f"{v:.1f}x",
                (i + off, v),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
                fontfamily=NUMF,
            )
    handles = [
        Line2D([], [], marker="s", ls="", color=c, markersize=8, label=lab) for lab, _, c in rows
    ]
    ax.legend(handles=handles, loc="upper right", handletextpad=0.3)
    footer(
        fig,
        "Mean of two warm passes on one VM; the stock run is from an earlier VM of the same type. MTP wins at every load, by less as the batch fills.",
    )
    save(fig, "final_sharegpt_v6e4")


def fig_readme(s3):
    """README banner: stock vs final (MTP k=7) on ShareGPT, one small panel per concurrency."""
    import csv

    from plot_style import ROOT

    fin = {}
    with open(ROOT / "results" / "final_sharegpt.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["run"] == "s-best-mtp7":
                fin.setdefault(int(r["concurrency"]), []).append(float(r["output_tok_s"]))
    conc = (1, 8, 32, 64)
    stock = series(s3, "w4x-tp4-ep.sg")
    final = [sum(fin[c]) / len(fin[c]) for c in conc]
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.3))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.62, bottom=0.04, wspace=0.12)
    h = fig.get_figheight()
    fig.text(
        0.012,
        0.975,
        "Up to 5.2x the stock setup on one TPU v6e-4",
        ha="left",
        va="top",
        fontsize=TY["title"][0],
        weight=TY["title"][1],
        color=INK,
    )
    fig.text(
        0.012,
        0.975 - 0.34 / h,
        "Gemma 4 26B-A4B, ShareGPT, output tokens/s. Gray: stock FP8. Blue: INT8, the fixes and MTP k=7",
        ha="left",
        va="top",
        fontsize=TY["sub"],
        color=INK2,
    )
    for ax, c, a, b in zip(axes, conc, stock, final):
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, b * 1.02)
        ax.set_ylim(2.2, -1.1)
        ax.text(0, -0.75, f"{c} request{'s' if c > 1 else ''}", fontsize=9, color=INK2, va="center")
        ax.text(
            b * 1.02,
            -0.75,
            f"{b / a:.1f}x",
            fontsize=11,
            color=INK,
            va="center",
            ha="right",
            weight="bold",
            fontfamily=NUMF,
        )
        for y, v, col in ((0.2, a, GRAY), (1.35, b, BLUE)):
            ax.add_patch(Rectangle((0, y - 0.32), v, 0.64, color=col, lw=0, zorder=3))
            inside = v > b * 0.45
            ax.text(
                v - b * 0.03 if inside else v + b * 0.03,
                y,
                f"{int(v + 0.5):,}",
                fontsize=8.5,
                va="center",
                ha="right" if inside else "left",
                fontfamily=NUMF,
                color="white" if inside else INK,
            )
    save(fig, "readme_v6e4")


# ---------------------------------------------------------------- explainer diagrams
def _canvas(h=3.4, w=9):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0.012, 0.06, 0.976, 0.72])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, color, alpha=1.0, hatch=None, ec=None):
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=color if not hatch else "none",
            alpha=alpha,
            edgecolor=ec or (color if hatch else "none"),
            hatch=hatch,
            lw=1 if (hatch or ec) else 0,
            zorder=3,
        )
    )


def diag_mxu(_=None):
    """TP=4 splits each 704-wide expert into 176-wide slices; EP keeps whole experts."""
    fig, ax = _canvas(3.6)
    header(
        fig,
        "Why expert parallelism fits the v6e matrix unit",
        "Width of one expert's matmul per chip, against the 256-wide MXU tile (Gemma 4 26B-A4B: 704 per expert)",
    )
    s = 72 / 768  # 768 = three tiles
    rows = [
        (6.6, "TP=4: a 176-wide slice per chip", [176], "31% of the tile is padding"),
        (1.6, "EP: whole 704-wide experts per chip", [256, 256, 192], "8% padding"),
    ]
    for y, label, fills, note in rows:
        ax.text(4, y + 2.35, label, fontsize=9.5, color=INK, va="bottom")
        ntiles = len(fills)
        for t in range(ntiles):
            x = 4 + t * 256 * s
            _box(ax, x, y, 256 * s - 0.6, 1.6, GRID)
            _box(ax, x, y, fills[t] * s - 0.6 if fills[t] < 256 else 256 * s - 0.6, 1.6, BLUE)
        ax.text(4 + ntiles * 256 * s + 1.5, y + 0.8, note, fontsize=9, color=INK2, va="center")
    handles = [
        Line2D([], [], marker="s", ls="", color=BLUE, markersize=9, label="useful work"),
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            color=GRID,
            markersize=9,
            label="padding inside a 256-wide tile",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, -0.12),
        ncol=2,
        fontsize=8.5,
        handletextpad=0.3,
    )
    save(fig, "mxu_tiles")


def diag_attention_block(_=None):
    """One 8,192-token compute block for a ~300-token sequence vs 512-token chunks that stop early."""
    fig, ax = _canvas(3.6)
    header(
        fig,
        "What the decode kernel computed for a 300-token sequence",
        "KV positions 0 to 8,192 (max-model-len) for one sequence; the kernel stops only at a compute-block edge",
    )
    s, live = 92 / 8192, 300
    for y, label, blk, note in [
        (6.6, "Stock: one 8,192-token compute block", 8192, "8,192 computed, 96% masked"),
        (1.6, "Fixed: 512-token compute blocks", 512, "512 computed, stops after block 1"),
    ]:
        ax.text(4, y + 2.35, label, fontsize=9.5, color=INK, va="bottom")
        ax.text(96, y + 2.35, note, fontsize=9, color=INK2, va="bottom", ha="right")
        for b0 in range(0, 8192, blk):
            computed = b0 < live
            _box(
                ax,
                4 + b0 * s,
                y,
                blk * s - (0.25 if blk < 8192 else 0),
                2,
                GRAY if computed else GRID,
                alpha=0.55 if computed else 1.0,
            )
        _box(ax, 4, y, live * s, 2, BLUE)
    handles = [
        Line2D([], [], marker="s", ls="", color=BLUE, markersize=9, label="real tokens (~300)"),
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            color=GRAY,
            alpha=0.55,
            markersize=9,
            label="computed, then masked",
        ),
        Line2D([], [], marker="s", ls="", color=GRID, markersize=9, label="skipped"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, -0.12),
        ncol=3,
        fontsize=8.5,
        handletextpad=0.3,
    )
    save(fig, "attention_block")


def diag_sliding_window(_=None):
    """A sliding layer at 8,000 tokens of KV: what is copied and computed after each change."""
    fig, ax = _canvas(4.6)
    header(
        fig,
        "Where a sliding-window layer starts reading",
        "One sequence with 8,000 tokens of KV, a 1,024-token window, 512-token compute blocks in one fetch block",
    )
    s, n, blk, win0 = 92 / 8192, 8000, 512, 8000 - 1024
    first = win0 // blk
    rows = [
        (7.3, "512-token blocks: copies all 8,000 tokens, computes 16 blocks", "copy", 0),
        (4.5, "+ start the compute loop at the window", "copy", first),
        (1.7, "+ start the copy at the window", "skip", first),
    ]
    for y, label, before, start in rows:
        ax.text(4, y + 1.7, label, fontsize=9.5, color=INK, va="bottom")
        for b in range(0, (n + blk - 1) // blk):
            x, w = 4 + b * blk * s, min(blk, n - b * blk) * s - 0.25
            if b >= start:
                _box(ax, x, y, w, 1.5, GRAY, alpha=0.55)
            elif before == "copy":
                _box(ax, x, y, w, 1.5, GRAY, hatch="////", ec=GRAY)
            else:
                _box(ax, x, y, w, 1.5, GRID)
        _box(ax, 4 + win0 * s, y, (n - win0) * s, 1.5, BLUE)
        note = {0: "13 of 16 blocks fully masked", first: "3 blocks computed"}[start]
        if before == "skip":
            note = "3 blocks copied and computed"
        ax.text(96, y + 1.7, note, fontsize=9, color=INK2, va="bottom", ha="right")
    handles = [
        Line2D([], [], marker="s", ls="", color=BLUE, markersize=9, label="inside the window"),
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            color=GRAY,
            alpha=0.55,
            markersize=9,
            label="copied and computed",
        ),
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            markerfacecolor="none",
            markeredgecolor=GRAY,
            markersize=9,
            label="copied only",
        ),
        Line2D([], [], marker="s", ls="", color=GRID, markersize=9, label="skipped"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, -0.04),
        ncol=4,
        fontsize=8.5,
        handletextpad=0.3,
    )
    save(fig, "sliding_window")


def diag_buckets(_=None):
    """Tokens per verify step at 64 requests vs the padded bucket, for k = 1, 3, 4, 7."""
    fig, ax = _canvas(4.0)
    header(
        fig,
        "Draft lengths of 1, 3 and 7 fill the batch buckets",
        "Tokens in one verify step at 64 concurrent requests, (k + 1) per sequence, padded up to 16, 32, ..., 2,048",
    )
    s = 54 / 512
    rows = [(1, 128), (3, 256), (4, 320), (7, 512)]
    for i, (k, n) in enumerate(rows):
        y = 7.6 - i * 2.3
        bucket = 1 << (n - 1).bit_length()
        ax.text(9, y + 0.7, f"k = {k}", fontsize=9.5, color=INK, va="center", ha="right")
        _box(ax, 11, y, bucket * s, 1.4, GRID)
        _box(ax, 11, y, n * s, 1.4, ORANGE if bucket > n else BLUE)
        pad = 100 * (bucket - n) / bucket
        note = f"{n} tokens in a {bucket} bucket" + (f", {pad:.1f}% padding" if pad else ", full")
        ax.text(
            11 + bucket * s + 1.2,
            y + 0.7,
            note,
            fontsize=9,
            color=INK2 if not pad else INK,
            va="center",
        )
    save(fig, "token_buckets")


def main():
    runs = load_warm()
    s3, _ = load_stage3()
    fig_journey(runs, s3)
    fig_attention_fix(s3)
    fig_mtp_after_fix(s3)
    fig_final(s3)
    fig_readme(s3)
    diag_mxu()
    diag_attention_block()
    diag_sliding_window()
    diag_buckets()


if __name__ == "__main__":
    main()
    if "PLOTS_THEME" not in os.environ:
        subprocess.run(
            [sys.executable, __file__],
            check=True,
            env={**os.environ, "PLOTS_THEME": "brand_dark", "PLOTS_SUFFIX": "-dark"},
        )
