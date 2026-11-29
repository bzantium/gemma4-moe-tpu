"""Shared theme, marks and data loaders for analysis/plots.py.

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
