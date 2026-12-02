"""Cover image for the blog post: docs/figures/cover.png (1600x900), drawn with plotkit's covers.

Usage: uv run --group figures python analysis/cover.py   (also writes cover_header.png, the same
cover without its title, for the top of the post)

The post's one idea, from "Surprise two": a 300-token sequence was computed as one 8,192-token
attention block, so 96% of the work was masked out. The block is drawn as 27 columns of KV cells
across the right side, so one lit column (the real tokens) is the true share, 300 of 8,192; the
masked rest fades into the dark. Layout `macro` on the `ink` surface.
"""

from __future__ import annotations

import pathlib

import numpy as np
import plotkit as pk
from matplotlib.patches import Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "cover.png"
OUT_HEADER = ROOT / "docs" / "figures" / "cover_header.png"


def cover(title=True):
    """title=False draws the block alone across the canvas: the cover shown above the post,
    under the page's own title (the titled one stays for cards and link previews)."""
    fig, ax, s = pk.cover_canvas("ink")
    x_start, y_lo, y_hi = (64 if title else 0), -2, 92
    cols = 27  # the whole block across the right side: 1 of 27 columns is 300 of 8,192 (3.7%)
    cell = (pk.cover.W - x_start) / cols
    if not title:  # centered: equal margins left and right, one gap wide
        x_start = cell * 0.23 / 2
    gap = cell * 0.23
    rows = int((y_hi - y_lo) / cell) + 1
    rng = np.random.default_rng(4)
    for c in range(cols):
        x = x_start + c * cell
        for r in range(rows):
            y = y_lo + r * cell
            if c == 0:  # the real tokens
                col, a = s.accent, 0.75 + 0.25 * rng.random()
            else:  # masked positions fade into the dark across the block
                col, a = pk.shade(s.line, 0.25), max(0.16, 1 - c / 25)
            ax.add_patch(
                Rectangle((x, y), cell - gap, cell - gap, color=col, alpha=a, lw=0, zorder=2)
            )
    if title:
        pk.cover_title(ax, s, ["The", "Bottleneck", "Wasn't the", "Experts"], x=8, y=56, size=27)
        pk.cover_label(ax, s, 8, 24, "300 tokens of work,", size=10, color=s.accent)
        pk.cover_label(ax, s, 8, 19.5, "8,192 tokens of compute", size=10)
        pk.cover_label(ax, s, 8, 10, "Gemma 4 MoE on TPU v6e  |  vLLM-TorchTPU", size=8)
    return fig


if __name__ == "__main__":
    print("wrote", pk.save_cover(cover(), OUT))
    print("wrote", pk.save_cover(cover(title=False), OUT_HEADER))
