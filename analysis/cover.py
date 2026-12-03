"""Cover candidates for the blog post (1600 x 900, one image), drawn with plotkit's covers.

Usage: uv run --group figures python analysis/cover.py

The cover carries no title: the title ("The Bottleneck Wasn't the Experts") is printed next to it
on the post, on cards and in link previews. The cover shows what the title doesn't say: what the
bottleneck was. From "Surprise two": a 300-token sequence was computed as one 8,192-token attention
block, so 96% of the work was masked out; 512-token blocks stop after the first one.

  grid       ink        the block across the whole frame: 1 of 27 columns lit (300 / 8,192)
  blocks     blueprint  one 8,192-token block against 512-token blocks, at true widths, with the
                        attention share of a decode step (52% at 64 requests) as the message
  ring       night      96% of the block masked, as one ring cropped by the frame

The chosen one is also written as docs/figures/cover.png (the blog's cover-blocks.png).
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import plotkit as pk
from matplotlib.patches import Rectangle, Wedge

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
TITLE = "The Bottleneck Wasn't the Experts"  # card preview only, never drawn
REAL, BLOCK, SMALL = 300, 8192, 512  # tokens: the sequence, the old KV block, the new one
MASKED = 1 - REAL / BLOCK  # 0.963


def dim(ax, s, x0, x1, y, text, tick=1.5, size=11, color=None):
    """A horizontal dimension line with end ticks and a label above it."""
    ax.plot([x0, x1], [y, y], color=s.ink2, lw=0.9, zorder=5)
    for x in (x0, x1):
        ax.plot([x, x], [y - tick, y + tick], color=s.ink2, lw=0.9, zorder=5)
    pk.cover_label(ax, s, (x0 + x1) / 2, y + 3.5, text, size=size, ha="center",
                   color=color or s.ink)  # fmt: skip


def grid():
    """The whole frame is the block; one column (the real tokens) is lit, the rest fades."""
    fig, ax, s = pk.cover_canvas("ink")
    cols = 27  # 1 of 27 columns is 300 of 8,192 (3.7%)
    x0, x1, y_lo, y_top = 8, 152, -3, 72
    cell = (x1 - x0) / cols
    gap = cell * 0.24
    rows = int((y_top - y_lo) / cell)
    rng = np.random.default_rng(4)
    for c in range(cols):
        for r in range(rows):
            if c == 0:
                col, a = s.accent, 0.75 + 0.25 * rng.random()
            else:
                col, a = pk.shade(s.line, 0.25), max(0.14, 1 - c / 25)
            ax.add_patch(Rectangle((x0 + c * cell, y_lo + r * cell), cell - gap, cell - gap,
                                   color=col, alpha=a, lw=0, zorder=2))  # fmt: skip
    top = y_lo + rows * cell + 3
    dim(ax, s, x0, x0 + cell - gap, top, "300", color=s.accent)
    dim(ax, s, x0 + cell + 2, x1 - gap, top, "7,892 computed, then masked")
    return fig


def blocks():
    """Before: one 8,192-token block, 300 tokens real. After: 512-token blocks, only the first runs.

    Labels say tokens, not kernel block names, so the cover reads without knowing the kernel; the
    message names what the blocks are and how much of a decode step they took (52% at 64 requests).
    """
    fig, ax, s = pk.cover_canvas("blueprint", glow=(80, 45))
    pk.cover_grid(ax, s, step=5, major=4)
    x0, w, h = 12, 136, 13
    u = w / BLOCK  # units per token
    pk.cover_message(ax, s, x0, 76, "attention took 52% of a decode step")
    # before: one block, the real tokens lit, the rest masked (hatched)
    yb = 44
    ax.add_patch(Rectangle((x0, yb), w, h, facecolor="none", edgecolor=s.ink, lw=1.2,
                           hatch="////", zorder=3))  # fmt: skip
    ax.add_patch(Rectangle((x0, yb), REAL * u, h, color=s.accent, lw=0, zorder=4))
    pk.cover_label(ax, s, x0, yb + h + 4, "stock decode kernel: 300 real tokens, 8,192 computed",
                   size=12, color=s.ink)  # fmt: skip
    # after: 16 blocks of 512; the first runs (with the real tokens in it), the rest are skipped
    ya = 14
    for k in range(BLOCK // SMALL):
        bx = x0 + k * SMALL * u
        ax.add_patch(Rectangle((bx + 0.35, ya), SMALL * u - 0.7, h, facecolor="none",
                               edgecolor=s.ink if k == 0 else s.ink2, lw=1.2 if k == 0 else 0.9,
                               ls="-" if k == 0 else (0, (2, 2)), zorder=3))  # fmt: skip
    ax.add_patch(Rectangle((x0 + 0.35, ya), REAL * u, h, color=s.accent, lw=0, zorder=4))
    pk.cover_label(ax, s, x0, ya + h + 4, "512-token compute blocks: 300 real tokens, 512 computed",
                   size=12, color=s.ink)  # fmt: skip
    return fig


def ring():
    """96% of the attention block masked: a huge ring, nearly all of it dark."""
    fig, ax, s = pk.cover_canvas("night", glow=(100, 45))
    cx, cy, r = 100, 45, 66
    real_deg = 360 * REAL / BLOCK
    a0 = (
        180 - real_deg / 2
    )  # the real share sits on the left, where the frame doesn't crop the ring
    ax.add_patch(Wedge((cx, cy), r, a0 + real_deg, a0 + 360, width=16, color=s.line, zorder=2))
    ax.add_patch(Wedge((cx, cy), r, a0, a0 + real_deg, width=16, color=s.accent, zorder=3))
    for k in range(0, 100, 5):
        a = math.radians(90 - k * 3.6)
        r1, r2 = r - 19, r - (22.5 if k % 25 == 0 else 21)
        ax.plot([cx + r1 * math.cos(a), cx + r2 * math.cos(a)],
                [cy + r1 * math.sin(a), cy + r2 * math.sin(a)], color=s.ink2, lw=1, zorder=2)  # fmt: skip
    ax.text(cx, cy + 3, f"{MASKED:.0%}", fontsize=72, weight="bold", color=s.ink,
            fontfamily=pk.SANS, ha="center", va="center", zorder=4)  # fmt: skip
    pk.cover_label(ax, s, cx, cy - 12, "of the attention block, masked", size=12, ha="center")
    return fig


CANDIDATES = {"grid": grid, "blocks": blocks, "ring": ring}
CHOSEN = "blocks"

if __name__ == "__main__":
    paths = [pk.save_cover(fn(), OUT / f"cover_{name}.png") for name, fn in CANDIDATES.items()]
    paths.append(pk.save_cover(CANDIDATES[CHOSEN](), OUT / "cover.png"))
    for p in paths:
        print("wrote", p)
    paths.pop()
    sheet = pk.contact_sheet(paths, OUT / "cover_sheet.png", title=TITLE)
    print("wrote", sheet)
