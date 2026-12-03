"""Animated diagram for the blog post, drawn with plotkit's pk.animate.

Usage: uv run --group figures python analysis/animations.py
  -> docs/figures/attention_block_anim[-dark].{mp4,webm,png}

attention_block_anim: the attention_block diagram in motion. One sweep, at the same (schematic)
speed in both rows, walks a 300-token sequence's KV positions. With the stock block size the kernel
computes the whole 8,192-token block and masks 96% of it; with 512-token compute blocks it stops at
the end of the first block and skips the other 15. Each row's note appears when its sweep stops, with
the real token counts (a running counter was read as a result from a mid-sweep frame). There
is deliberately no time bar: 512 / 8,192 would suggest a 16x speedup, while the measured per-call
time went from 291 to 54 us (the post's table), so the animation shows work, not time.
"""

from __future__ import annotations

import pathlib

import plotkit as pk
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
BLOCK, SMALL, REAL = 8192, 512, 300
SWEEP_FRAMES = 150  # 8,192 positions in 5 s at 30 fps (plus 7 frames for the sweep to fade out)
X0, X1 = 4, 96


def attention_block_anim():
    t = pk.current()
    fig, ax = pk.canvas(
        "wide", height=4.2, title="What the decode kernel computed for a 300-token sequence",
        subtitle="KV positions 0 to 8,192 for one sequence, swept at the same (schematic) speed; "
                 "the kernel stops only at a compute-block edge",
        bottom=0.16,
    )  # fmt: skip
    u = (X1 - X0) / BLOCK  # drawing units per token
    rows = []
    for y, label, blk, final in [
        (6.2, "Stock: one 8,192-token compute block", BLOCK, "8,192 computed, 96% masked"),
        (1.6, "Fixed: 512-token compute blocks", SMALL, "512 computed, stops after block 1"),
    ]:
        ax.text(X0, y + 2.35, label, fontsize=pk.fs(9.5), color=t.ink, va="bottom")
        note = ax.text(X1, y + 2.35, "", fontsize=pk.fs(9), color=t.ink2, va="bottom", ha="right")
        blocks = []
        for b0 in range(0, BLOCK, blk):
            gap = 0.25 if blk < BLOCK else 0
            r = Rectangle((X0 + b0 * u, y), blk * u - gap, 2, facecolor=t.bg, edgecolor=t.grid,
                          lw=1, zorder=2)  # fmt: skip
            ax.add_patch(r)
            blocks.append(r)
        masked = Rectangle((X0 + REAL * u, y), 0, 2, color=t.gray, alpha=0.55, lw=0, zorder=3)
        real = Rectangle((X0, y), 0, 2, color=t.blue, lw=0, zorder=4)
        ax.add_patch(masked)
        ax.add_patch(real)
        (head,) = ax.plot([X0, X0], [y, y + 2], color=t.orange, lw=1.6, zorder=5)  # the sweep
        stop = BLOCK if blk == BLOCK else SMALL  # where this kernel stops: a compute-block edge
        rows.append(dict(y=y, blocks=blocks, masked=masked, real=real, head=head, note=note,
                         stop=stop, final=final))  # fmt: skip
    handles = [
        Line2D([], [], marker="s", ls="", color=t.blue, markersize=9, label="real tokens (~300)"),
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            color=t.gray,
            alpha=0.55,
            markersize=9,
            label="computed, then masked",
        ),  # fmt: skip
        Line2D([], [], marker="s", ls="", color=t.grid, markersize=9, label="skipped"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, -0.06), ncol=3,
              fontsize=pk.fs(8.5), handletextpad=0.3, frameon=False)  # fmt: skip

    def update(i):
        pos = min(BLOCK, BLOCK * i / SWEEP_FRAMES)  # the sweep, in tokens
        for r in rows:
            done = pos >= r["stop"]
            p = min(pos, r["stop"])
            r["real"].set_width(min(p, REAL) * u)
            r["masked"].set_width(max(0.0, p - REAL) * u)
            r["head"].set_xdata([X0 + p * u] * 2)
            stop_f = r["stop"] / BLOCK * SWEEP_FRAMES  # the frame this row reaches its stop
            r["head"].set_alpha(1 - pk.beat(i, stop_f, 6, "out"))  # the sweep fades out there
            r["note"].set_text(r["final"] if done else "")  # no running count: a mid-sweep number read as a result
            for k, b in enumerate(r["blocks"]):  # blocks past the stop are skipped, not computed:
                if r["stop"] < BLOCK and k * SMALL >= r["stop"]:  # they gray out left to right
                    b.set_facecolor(pk.mix(t.bg, t.grid, pk.beat(i, stop_f + 2 * k, 8, "out")))

    return fig, update


if __name__ == "__main__":
    a = pk.animate(
        attention_block_anim, "attention_block_anim", OUT, frames=SWEEP_FRAMES + 8, fps=30,
        hold=2.0,
        alt="A sweep walks a 300-token sequence's KV positions: the stock kernel computes the whole "
            "8,192-token block and masks 96% of it, while 512-token compute blocks stop after the "
            "first block and skip the other 15",
    )  # fmt: skip
    for p in a:
        print("wrote", p, pathlib.Path(p).stat().st_size // 1024, "KB")
