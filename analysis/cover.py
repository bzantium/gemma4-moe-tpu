"""Cover image for the blog post: docs/figures/cover.png (1600x900), drawn with plotkit's covers.

Usage: uv run --group figures python analysis/cover.py

The post's one idea, from "Surprise two": a 300-token sequence was computed as one 8,192-token
attention block, so most of the work was masked out. The block is drawn as a grid of KV cells that
runs off the frame; only the first few columns (the real tokens) are lit, and the masked rest fades
into the dark. Layout `macro` on the `ink` surface.
"""

from __future__ import annotations

import pathlib

import numpy as np
import plotkit as pk
from matplotlib.patches import Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "cover.png"


def cover():
    fig, ax, s = pk.cover_canvas("ink")
    cell, gap = 3.0, 0.7
    x_start, y_lo, y_hi = 64, -2, 92
    rows = int((y_hi - y_lo) / cell)
    real_cols = 3  # the real tokens; the block continues past the right edge
    rng = np.random.default_rng(4)
    for c in range(40):
        x = x_start + c * cell
        if x > 162:
            break
        for r in range(rows):
            y = y_lo + r * cell
            if c < real_cols:
                col, a = s.accent, 0.75 + 0.25 * rng.random()
            else:  # masked positions fade into the dark the further the block runs
                col, a = pk.shade(s.line, 0.25), max(0.18, 1 - c / 30)
            ax.add_patch(
                Rectangle((x, y), cell - gap, cell - gap, color=col, alpha=a, lw=0, zorder=2)
            )
    pk.cover_title(ax, s, ["The", "Bottleneck", "Wasn't the", "Experts"], x=8, y=52, size=27)
    pk.cover_label(ax, s, 8, 16, "300 tokens of work,", size=10, color=s.accent)
    pk.cover_label(ax, s, 8, 11.5, "8,192 tokens of compute", size=10)
    return fig


if __name__ == "__main__":
    print("wrote", pk.save_cover(cover(), OUT))
