"""Figures for the README and blog, drawn from results/*.tsv.

Usage: python analysis/plots.py   (writes docs/figures/*.png and *.svg)

Design rules (kept in one place so every figure matches):
- Two sets: light (`<name>.png`, theme "brand") and dark (`<name>-dark.png`, theme "brand_dark"),
  matching the blog's light and dark surfaces. Other themes in THEMES were candidates.
- Geist for text and Geist Mono for tick labels and numbers (docs/fonts, SIL OFL). A bold 16pt
  title, quieter 9pt axes.
- Categorical slots in fixed order (story/k=2, contrast/k=4, k=1), validated for CVD separation
  and 3:1 contrast on each surface. Baselines and "before" values are neutral gray.
- 2px lines, 8px markers with a 2px surface-colored ring, hairline gridlines, no spines except
  the baseline, bars at most 24px thick with a 4px rounded data end.
- One y-axis per panel. Two measures means two panels, never a second axis.
- A legend for two or more series, plus selective direct labels (line ends, bar caps).
"""

from __future__ import annotations

import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import os

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(os.environ.get("PLOTS_OUT", ROOT / "docs" / "figures"))
for _ttf in pathlib.Path(os.environ.get("PLOTS_FONTS", ROOT / "docs" / "fonts")).glob("*.ttf"):
    font_manager.fontManager.addfont(str(_ttf))

# Themes. Every categorical trio was run through the dataviz palette validator (all-pairs CVD and
# normal-vision separation pass; light themes need direct labels where contrast is under 3:1).
# Slots: BLUE = the story series / k=2, ORANGE = k=4 / contrast series, AQUA = k=1.
THEMES = {
    "current": dict(
        font=["Inter"],
        bg="#ffffff",
        ink="#191919",
        ink2="#666666",
        grid="#e7e7e7",
        axis="#c2c2c2",
        gray="#9c9c9c",
        c=("#257de0", "#f47230", "#00b894"),
        rule=None,
    ),
    "okabe": dict(
        font=["Inter"],
        bg="#ffffff",
        ink="#1a1a1a",
        ink2="#5f5f5f",
        grid="#ececec",
        axis="#c8c8c8",
        gray="#a0a0a0",
        c=("#0072B2", "#E69F00", "#009E73"),
        rule=None,
    ),
    "brand": dict(
        font=["Geist", "Inter"],
        bg="#ffffff",
        ink="#16161d",
        ink2="#4a4a57",
        grid="#ececf1",
        axis="#d4d4dc",
        gray="#a1a1aa",
        c=("#4f46e5", "#e8731c", "#0f9d8a"),
        rule=None,
    ),
    "editorial": dict(
        font=["Inter"],
        bg="#ffffff",
        ink="#121212",
        ink2="#595959",
        grid="#d9d9d9",
        axis="#121212",
        gray="#b7c6cf",
        c=("#006BA2", "#E3120B", "#3EBCD2"),
        rule="#E3120B",
    ),
    "brand_dark": dict(
        font=["Geist", "Inter"],
        bg="#12151d",
        ink="#ececf1",
        ink2="#b4b6c3",
        grid="#232733",
        axis="#313646",
        gray="#7d8193",
        c=("#7c7ff5", "#d97a26", "#1fae96"),
        rule=None,
    ),
}
T = THEMES[os.environ.get("PLOTS_THEME", "brand")]
SUFFIX = os.environ.get("PLOTS_SUFFIX", "")
BG, INK, INK2, GRID, AXIS, GRAY = T["bg"], T["ink"], T["ink2"], T["grid"], T["axis"], T["gray"]
BLUE, ORANGE, AQUA = T["c"]
# Type presets. "base" is the original; the others tighten the hierarchy (bolder, larger title,
# quieter axes). "mono" sets tick labels and numeric annotations in Geist Mono.
TYPES = {
    "base": dict(sans=None, num=None, title=(14, "semibold"), sub=10, tick=9.5, label=10, foot=8),
    "refined": dict(sans=None, num=None, title=(16, "bold"), sub=10.5, tick=9, label=9, foot=7.5),
    "mono": dict(
        sans=None, num="Geist Mono", title=(16, "bold"), sub=10.5, tick=8.5, label=9, foot=7.5
    ),
    "inter": dict(sans="Inter", num=None, title=(16, "bold"), sub=10.5, tick=9, label=9, foot=7.5),
}
TY = TYPES[os.environ.get("PLOTS_TYPE", "mono")]
if TY["sans"]:
    T = dict(T, font=[TY["sans"]])
NUMF = TY["num"]
CONC = [1, 8, 32, 64]
DPI = 200


def _font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in T["font"] + ["Inter", "Source Sans 3", "DejaVu Sans"]:
        if name in names:
            return name
    return "sans-serif"


plt.rcParams.update(
    {
        "font.family": _font(),
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": TY["tick"],
        "ytick.labelsize": TY["tick"],
        "axes.labelsize": TY["label"],
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "savefig.facecolor": BG,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "svg.fonttype": "none",
    }
)


if NUMF:
    import re as _re

    _NUM = _re.compile(r"^[\s+\-\u2212]?[\d,.]+(%|x)?(\s+\(.*\))?$")
    _annotate = matplotlib.axes.Axes.annotate

    def _num_annotate(self, text, *a, **k):
        if _NUM.match(str(text)):
            k.setdefault("fontfamily", NUMF)
        return _annotate(self, text, *a, **k)

    matplotlib.axes.Axes.annotate = _num_annotate


# ---------------------------------------------------------------- data
def load_warm() -> dict[str, dict[int, dict[str, float]]]:
    """run -> concurrency -> metrics, from results/warm_runs.tsv."""
    runs: dict[str, dict[int, dict[str, float]]] = {}
    with open(ROOT / "results" / "warm_runs.tsv") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            keys = ["tok_s", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99", "itl_p50"]
            runs.setdefault(p[0], {})[int(p[1])] = dict(zip(keys, map(float, p[2:8])))
    return runs


def load_single_pass() -> dict[str, dict[int, float]]:
    """The 2026-11-27 single-pass v6e-4 sweep (results/v6e-4/summary.tsv)."""
    out: dict[str, dict[int, float]] = {}
    with open(ROOT / "results" / "v6e-4" / "summary.tsv") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r and not r[0].startswith("#")]
    head = rows[0]
    for r in rows[1:]:
        d = dict(zip(head, r))
        try:
            out.setdefault(d["run"], {})[int(d["concurrency"])] = float(d["output_tok_s"])
        except (KeyError, ValueError):
            continue
    return out


def series(runs, name, key="tok_s"):
    r = runs.get(name, {})
    return [r[c][key] if c in r else None for c in CONC]


# ---------------------------------------------------------------- chrome
def style_axes(ax, ylabel: str | None = None):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, labelpad=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if NUMF:
        ax.tick_params(axis="both", labelfontfamily=NUMF)


def header(fig, title: str, subtitle: str):
    if T["rule"]:  # editorial: a short color rule above the title
        fig.add_artist(
            Rectangle((0.012, 0.992), 0.06, 0.008, transform=fig.transFigure, color=T["rule"], lw=0)
        )
    fig.text(
        0.012,
        0.975,
        title,
        ha="left",
        va="top",
        fontsize=TY["title"][0],
        weight=TY["title"][1],
        color=INK,
    )
    fig.text(0.012, 0.905, subtitle, ha="left", va="top", fontsize=TY["sub"], color=INK2)


def footer(fig, note: str):
    fig.text(0.012, 0.02, note, ha="left", va="bottom", fontsize=TY["foot"], color=INK2, alpha=0.85)


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}{SUFFIX}.png", dpi=DPI)
    fig.savefig(OUT / f"{name}{SUFFIX}.svg")
    plt.close(fig)
    print("wrote", OUT / f"{name}{SUFFIX}.png")


def line(ax, ys, color, label, end_label=None, z=3):
    xs = [i for i, y in enumerate(ys) if y is not None]
    vs = [y for y in ys if y is not None]
    ax.plot(
        xs,
        vs,
        color=color,
        lw=2,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=z,
        label=label,
    )
    ax.scatter(xs, vs, s=64, color=color, edgecolor=BG, linewidth=2, zorder=z + 1)
    if end_label and xs:
        ax.annotate(
            end_label,
            (xs[-1], vs[-1]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9.5,
            color=INK,
        )


def bar(ax, x, h, width, color, px_radius=4):
    """A bar with a 4px rounded data end and a square baseline (works for negative h)."""
    if h == 0:
        return
    fig = ax.figure
    fig.canvas.draw()  # limits are fixed by the caller before bars are drawn
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (px_radius, px_radius)])
    rx, ry = abs(x1 - x0), abs(y1 - y0)
    lo, hgt = (0, h) if h > 0 else (h, -h)
    r = min(rx, ry * width / max(rx, 1e-9) if False else rx)
    patch = FancyBboxPatch(
        (x - width / 2, lo),
        width,
        hgt,
        boxstyle=f"round,pad=0,rounding_size={r}",
        mutation_aspect=ry / rx,
        color=color,
        linewidth=0,
        zorder=3,
    )
    ax.add_patch(patch)
    sq = min(hgt, 2 * ry)  # square the baseline end
    ax.add_patch(
        Rectangle(
            (x - width / 2, 0 if h > 0 else -sq), width, sq, color=color, linewidth=0, zorder=3
        )
    )


def bar_width_data(ax, px=22):
    ax.figure.canvas.draw()
    inv = ax.transData.inverted()
    (x0, _), (x1, _) = inv.transform([(0, 0), (px, 0)])
    return abs(x1 - x0)


def set_conc_xaxis(ax, label="Concurrent requests"):
    ax.set_xticks(range(len(CONC)), [str(c) for c in CONC])
    ax.set_xlim(-0.5, len(CONC) - 0.5)
    ax.set_xlabel(label, color=INK2, labelpad=6)


# ---------------------------------------------------------------- figures
def fig_layouts(runs):
    """v6e-8: what each parallelism choice buys, throughput vs concurrency."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.10, right=0.84, top=0.82, bottom=0.17)
    header(
        fig,
        "Expert parallelism is the layout that pays on v6e-8",
        "Output tokens/s, Gemma 4 26B-A4B FP8, 256-token prompts, 128 output tokens",
    )
    style_axes(ax, "Output tokens/s")
    set_conc_xaxis(ax)
    # TP=8 and DP converge at c=64, so their identity rides the legend; only the story line is end-labelled.
    line(ax, series(runs, "w8-tp8"), GRAY, "TP=8")
    line(ax, series(runs, "w8-dp2-tp4-ep"), ORANGE, "DP=2 × TP=4 + EP")
    line(ax, series(runs, "w8-tp8-ep"), BLUE, "TP=8 + EP", "TP=8 + EP  3,186", z=5)
    ax.set_ylim(0, 3600)
    ax.legend(loc="upper left", handlelength=1.4)
    footer(fig, "vllm-torchtpu 0.33.0 on TPU v6e-8. EP runs with USE_MOE_SPARSE_CORE=0.")
    save(fig, "layouts_v6e8")


def fig_mtp(runs):
    """MTP gain over the same layout without MTP, per concurrency, v6e-4 and v6e-8."""
    # Colour follows k (the entity): k=2 slot 1, k=4 slot 2, k=1 slot 3, in every panel.
    ks = [("k=1", AQUA), ("k=2", BLUE), ("k=4", ORANGE)]
    panels = [
        ("v6e-4, TP=4 + EP", "w4-tp4-ep", [(k, f"w4-tp4-ep-mtp{k[-1]}", c) for k, c in ks]),
        ("v6e-8, TP=8 + EP", "w8-tp8-ep", [(k, f"w8-tp8-ep-mtp{k[-1]}", c) for k, c in ks]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.78, bottom=0.17, wspace=0.12)
    header(
        fig,
        "Fewer draft tokens hold up as load grows",
        "Change in output tokens/s from MTP, against the same layout without MTP",
    )
    for ax, (title, base, variants) in zip(axes, panels):
        style_axes(ax, "Change vs no MTP" if ax is axes[0] else None)
        ax.set_title(title, color=INK2, fontsize=10, weight="normal")
        set_conc_xaxis(ax)
        ax.set_ylim(-50, 140)
        ax.axhline(0, color=AXIS, lw=1, zorder=2)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0")
        )
        w = bar_width_data(ax, 16)
        gap = bar_width_data(ax, 2)
        b = series(runs, base)
        n = len(variants)
        offs = [(j - (n - 1) / 2) * (w + gap) for j in range(n)]
        pcts = {}
        for (lab, run, color), off in zip(variants, offs):
            v = series(runs, run)
            for i, (bb, vv) in enumerate(zip(b, v)):
                if bb and vv:
                    pcts[(lab, i)] = (off, 100 * (vv / bb - 1))
                    bar(ax, i + off, pcts[(lab, i)][1], w, color)
        # Label selectively: the best k at each concurrency, and every loss.
        for i in range(len(CONC)):
            here = {lab: v for (lab, j), v in pcts.items() if j == i}
            if not here:
                continue
            best = max(here, key=lambda k: here[k][1])
            for lab, (off, pct) in here.items():
                if lab == best or pct < 0:
                    ax.annotate(
                        f"{pct:+.0f}%",
                        (i + off, pct),
                        xytext=(0, 4 if pct > 0 else -4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if pct > 0 else "top",
                        fontsize=8,
                        color=INK,
                    )
        handles = [
            Line2D([], [], marker="s", ls="", color=c, markersize=8, label=f"MTP {lab}")
            for lab, _, c in variants
        ]
        if ax is axes[0]:
            ax.legend(
                handles=handles,
                loc="upper right",
                handletextpad=0.3,
                title="Labels: best k, and losses",
                title_fontsize=8,
            )
    footer(
        fig,
        "Drafter google/gemma-4-26B-A4B-it-assistant with the loader fix from vllm-project/vllm-torchtpu#3864.",
    )
    save(fig, "mtp_gain")


def fig_cold_warm(runs, single):
    """The single-pass sweep against the warm pass, v6e-4 TP=4 + EP."""
    cold = [single.get("tp4-ep-nosc", {}).get(c) for c in CONC]
    warm = series(runs, "w4-tp4-ep")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.17)
    header(
        fig,
        "One benchmark pass understated TP=4 + EP by up to 41%",
        "v6e-4, TP=4 + EP, output tokens/s: one sweep vs the second of two identical sweeps",
    )
    style_axes(ax, "Output tokens/s")
    set_conc_xaxis(ax)
    ax.set_ylim(0, 2700)
    w = bar_width_data(ax, 22)
    gap = bar_width_data(ax, 3)
    for i, (c, h) in enumerate(zip(cold, warm)):
        if c:
            bar(ax, i - (w + gap) / 2, c, w, GRAY)
        if h:
            bar(ax, i + (w + gap) / 2, h, w, BLUE)
            # Warm bar carries its value; the gray bar carries how far below it the single pass was.
            ax.annotate(
                f"{h:,.0f}",
                (i + (w + gap) / 2, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=INK,
            )
            if c:
                ax.annotate(
                    f"{100 * (c / h - 1):+.0f}%",
                    (i - (w + gap) / 2, c),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=INK2,
                )
    handles = [
        Line2D(
            [], [], marker="s", ls="", color=GRAY, markersize=8, label="Single pass (cold shapes)"
        ),
        Line2D([], [], marker="s", ls="", color=BLUE, markersize=8, label="Warm pass"),
    ]
    ax.legend(handles=handles, loc="upper left", handletextpad=0.3)
    footer(
        fig,
        "Same server flags and prompts. In the single pass, requests that hit an uncompiled batch shape waited for XLA.",
    )
    save(fig, "cold_vs_warm")


def fig_scaling(runs):
    """v6e-4 vs v6e-8 with TP + EP: total throughput and throughput per chip (two panels, one axis each)."""
    v4, v8 = series(runs, "w4-tp4-ep"), series(runs, "w8-tp8-ep")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.78, bottom=0.17, wspace=0.3)
    header(
        fig,
        "v6e-8 is faster; v6e-4 does more per chip",
        "TP + EP, no MTP. Left: output tokens/s. Right: output tokens/s per chip",
    )
    for ax, (title, a, b) in zip(
        axes,
        [
            ("Total", v4, v8),
            ("Per chip", [x / 4 if x else None for x in v4], [x / 8 if x else None for x in v8]),
        ],
    ):
        style_axes(ax)
        ax.set_title(title, color=INK2, fontsize=10, weight="normal")
        set_conc_xaxis(ax)
        line(ax, a, GRAY, "v6e-4", "v6e-4")
        line(ax, b, BLUE, "v6e-8", "v6e-8", z=5)
        ax.set_ylim(0, max(v for v in a + b if v) * 1.15)
    axes[0].legend(loc="upper left", handlelength=1.4)
    footer(
        fig, "vllm-torchtpu 0.33.0, FP8 weights and KV cache, 256-token prompts, 128 output tokens."
    )
    save(fig, "scaling_v6e4_v6e8")


def load_acceptance() -> dict[str, float]:
    out = {}
    with open(ROOT / "results" / "mtp_acceptance.tsv") as f:
        for line in f:
            if line.startswith("#") or line.startswith("run") or not line.strip():
                continue
            p = line.split("\t")
            out[p[0]] = float(p[2])
    return out


def fig_verify(runs, acc):
    """Why the best k falls with load: implied step-time cost of verification vs the acceptance length.

    With c requests in flight, output tokens/s = c * L / step_time, so the step-time ratio
    implied by the measurements is S = L / G, with G the throughput gain over no MTP. MTP wins
    while S < L. The gray hairline at k + 1 is the cost if step time grew with every extra token.
    """
    base = series(runs, "w4-tp4-ep")
    ks = [(1, AQUA), (2, BLUE), (4, ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.17, wspace=0.1)
    header(
        fig,
        "Checking drafts is cheap at low load and costly at high load",
        "v6e-4, TP=4 + EP. Implied decode-step time with MTP, relative to no MTP. MTP wins while the line stays under L",
    )
    for ax, (k, color) in zip(axes, ks):
        run = f"w4-tp4-ep-mtp{k}"
        L = acc.get(run)
        v = series(runs, run)
        style_axes(ax, "Step time vs no MTP" if ax is axes[0] else None)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(
                lambda x, _: f"{x:.0f}x" if x == int(x) else f"{x:.1f}x"
            )
        )
        ax.set_title(f"k = {k}", color=INK2, fontsize=10, weight="normal")
        set_conc_xaxis(ax)
        ax.set_ylim(0.8, 5.3)
        ax.axhline(k + 1, color=AXIS, lw=1, zorder=2)
        ax.annotate(
            f"k + 1 = {k + 1} tokens checked",
            (len(CONC) - 0.5, k + 1),
            xytext=(-2, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            color=INK2,
        )
        if L is None or not any(v):
            continue
        ax.axhline(L, color=color, lw=1, zorder=2, alpha=0.6)
        ax.annotate(
            f"break-even: L = {L:.2f}",
            (-0.45, L),
            xytext=(0, -4),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=8,
            color=INK,
        )
        S = [L / (vv / bb) if vv and bb else None for vv, bb in zip(v, base)]
        line(ax, S, color, f"k={k}")
        ax.annotate(
            f"{S[-1]:.1f}x",
            (len(CONC) - 1, S[-1]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=INK,
        )
    footer(
        fig,
        "L = mean acceptance length from the server's SpecDecoding metrics. Step-time ratio = L / (MTP tokens/s ÷ no-MTP tokens/s).",
    )
    save(fig, "mtp_verify_cost")


# ---------------------------------------------------------------- v6e-4 figures (results/stage3.tsv)
def load_stage3() -> tuple[dict, dict]:
    """(run.preset -> concurrency -> metrics, run.preset -> L) from results/stage3.tsv."""
    runs: dict[str, dict[int, dict[str, float]]] = {}
    acc: dict[str, float] = {}
    with open(ROOT / "results" / "stage3.tsv") as f:
        for d in csv.DictReader(f, delimiter="\t"):
            key = f"{d['run']}.{d['preset']}"
            runs.setdefault(key, {})[int(d["concurrency"])] = {"tok_s": float(d["output_tok_s"])}
            if d.get("mean_acceptance_length"):
                acc[key] = float(d["mean_acceptance_length"])
    return runs, acc


def fig_weights(runs, s3):
    """v6e-4 TP=4 + EP: FP8, FP8 with INT8 experts, BF16 and INT8 everywhere."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.10, right=0.80, top=0.80, bottom=0.17)
    header(
        fig,
        "On v6e, INT8 is the fast format, FP8 the slow one",
        "v6e-4, TP=4 + EP, output tokens/s by weight format, 256-token prompts, 128 output tokens",
    )
    style_axes(ax, "Output tokens/s")
    set_conc_xaxis(ax)
    line(ax, series(runs, "w4-tp4-ep"), GRAY, "FP8 checkpoint", "FP8  2,336")
    line(ax, series(s3, "w4x-int8moe-tp4-ep.r256"), ORANGE, "FP8, experts requantized to INT8")
    line(ax, series(s3, "w4x-bf16-tp4-ep.r256"), AQUA, "BF16 checkpoint", "BF16  2,810")
    line(
        ax,
        series(s3, "w4x-i8native-tp4-ep.r256"),
        BLUE,
        "INT8 (W8A8) checkpoint",
        "INT8  3,152",
        z=5,
    )
    ax.set_ylim(0, 3600)
    ax.legend(loc="upper left", handlelength=1.4)
    footer(
        fig,
        "vllm-torchtpu 0.33.0, FP8 KV cache. INT8: amd/gemma-4-26B-A4B-it-w8a8-llmcompressor, loaded natively (INT8 loader fix).",
    )
    save(fig, "weights_v6e4")


def fig_mtp_int8(s3):
    """MTP gain over no MTP on the INT8 checkpoint, random prompts vs ShareGPT."""
    ks = [
        ("k=1", "w4x-int8all-tp4-ep-mtp1", AQUA),
        ("k=2", "w4x-i8ckpt-tp4-ep-mtp2", BLUE),
        ("k=4", "w4x-i8ckpt-tp4-ep-mtp4", ORANGE),
    ]
    panels = [("Random, 256 in / 128 out", "r256"), ("ShareGPT", "sg")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.78, bottom=0.17, wspace=0.12)
    header(
        fig,
        "The best draft length falls as load grows",
        "v6e-4, TP=4 + EP, INT8 weights. Change in output tokens/s from MTP, against no MTP",
    )
    for ax, (title, pre) in zip(axes, panels):
        style_axes(ax, "Change vs no MTP" if ax is axes[0] else None)
        ax.set_title(title, color=INK2, fontsize=10, weight="normal")
        set_conc_xaxis(ax)
        ax.set_ylim(-45, 145)
        ax.axhline(0, color=AXIS, lw=1, zorder=2)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0")
        )
        w, gap = bar_width_data(ax, 16), bar_width_data(ax, 2)
        b = series(s3, f"w4x-i8ckpt-tp4-ep.{pre}")
        offs = [(j - 1) * (w + gap) for j in range(3)]
        pcts = {}
        for (lab, run, color), off in zip(ks, offs):
            for i, (bb, vv) in enumerate(zip(b, series(s3, f"{run}.{pre}"))):
                if bb and vv:
                    pcts[(lab, i)] = (off, 100 * (vv / bb - 1))
                    bar(ax, i + off, pcts[(lab, i)][1], w, color)
        for i in range(len(CONC)):
            here = {lab: v for (lab, j), v in pcts.items() if j == i}
            if not here:
                continue
            best = max(here, key=lambda k: here[k][1])
            for lab, (off, pct) in here.items():
                if lab == best or pct < 0:
                    ax.annotate(
                        f"{pct:+.0f}%",
                        (i + off, pct),
                        xytext=(0, 4 if pct > 0 else -4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if pct > 0 else "top",
                        fontsize=8,
                        color=INK,
                    )
        if ax is axes[0]:
            handles = [
                Line2D([], [], marker="s", ls="", color=c, markersize=8, label=f"MTP {lab}")
                for lab, _, c in ks
            ]
            ax.legend(
                handles=handles,
                loc="upper right",
                handletextpad=0.3,
                title="Labels: best k, and losses",
                title_fontsize=8,
            )
    footer(
        fig,
        "k=2 and k=4 use the AMD W8A8 checkpoint; k=1 the FP8 checkpoint requantized to INT8 at load (within 2% without MTP).",
    )
    save(fig, "mtp_gain_v6e4")


def fig_verify_bf16(s3, acc):
    """fig_verify on the BF16 checkpoint, random prompts (the one weight format with k = 1-4 all measured)."""
    base = series(s3, "w4x-bf16-tp4-ep.r256")
    ks = [(1, AQUA), (2, BLUE), (4, ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.17, wspace=0.1)
    header(
        fig,
        "Checking drafts is cheap at low load and costly at high load",
        "v6e-4, TP=4 + EP, BF16. Implied decode-step time with MTP, relative to no MTP. MTP wins while the line stays under L",
    )
    for ax, (k, color) in zip(axes, ks):
        run = f"w4x-bf16-tp4-ep-mtp{k}.r256"
        L, v = acc.get(run), series(s3, run)
        style_axes(ax, "Step time vs no MTP" if ax is axes[0] else None)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(
                lambda x, _: f"{x:.0f}x" if x == int(x) else f"{x:.1f}x"
            )
        )
        ax.set_title(f"k = {k}", color=INK2, fontsize=10, weight="normal")
        set_conc_xaxis(ax)
        ax.set_ylim(0.8, 5.3)
        ax.axhline(k + 1, color=AXIS, lw=1, zorder=2)
        ax.annotate(
            f"k + 1 = {k + 1} tokens checked",
            (len(CONC) - 0.5, k + 1),
            xytext=(-2, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            color=INK2,
        )
        if L is None or not any(v):
            continue
        ax.axhline(L, color=color, lw=1, zorder=2, alpha=0.6)
        ax.annotate(
            f"break-even: L = {L:.2f}",
            (-0.45, L),
            xytext=(0, -4),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=8,
            color=INK,
        )
        S = [L / (vv / bb) if vv and bb else None for vv, bb in zip(v, base)]
        line(ax, S, color, f"k={k}")
        ax.annotate(
            f"{S[-1]:.1f}x",
            (len(CONC) - 1, S[-1]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=INK,
        )
    footer(
        fig,
        "L = mean acceptance length from the server's SpecDecoding metrics. Step-time ratio = L / (MTP tokens/s ÷ no-MTP tokens/s).",
    )
    save(fig, "mtp_verify_cost_v6e4")


def main():
    runs = load_warm()
    single = load_single_pass()
    fig_layouts(runs)
    fig_mtp(runs)
    fig_cold_warm(runs, single)
    fig_scaling(runs)
    fig_verify(runs, load_acceptance())
    s3, acc3 = load_stage3()
    fig_weights(runs, s3)
    fig_mtp_int8(s3)
    fig_verify_bf16(s3, acc3)


if __name__ == "__main__":
    main()
    if (
        "PLOTS_THEME" not in os.environ
    ):  # default run: also draw the dark set (<name>-dark.png) for dark-mode readers
        import subprocess
        import sys

        subprocess.run(
            [sys.executable, __file__],
            check=True,
            env={**os.environ, "PLOTS_THEME": "brand_dark", "PLOTS_SUFFIX": "-dark"},
        )
