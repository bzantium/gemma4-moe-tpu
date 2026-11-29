"""Cover image for the blog post: docs/figures/cover.png (1600x900).

Usage: python analysis/cover.py

An original illustration, no third-party logos. Left: the title. Right: four TPU chips (a v6e-4)
whose experts sit quiet, and below them decode-attention tiles, one per sequence: each computes
8,192 KV positions while only a few hundred are real, which is where the time actually went.
"""

from __future__ import annotations

import pathlib
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
for ttf in (ROOT / "docs" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(ttf))

BG0, BG1 = "#0b0d12", "#1b1d3a"  # blog dark background into a deep indigo
INK = "#ececf1"
CHIP, CHIP_EDGE = "#171a2b", "#2c3150"
EXPERTS = ["#7c7ff5", "#d97a26", "#1fae96"]  # the figures' dark palette
W, H = 16, 9


def main():
    fig = plt.figure(figsize=(W, H), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Diagonal gradient background.
    yy, xx = np.mgrid[0:1:300j, 0:1:500j]
    t = np.clip(0.65 * xx + 0.35 * (1 - yy), 0, 1)[..., None]
    c0 = np.array(matplotlib.colors.to_rgb(BG0))
    c1 = np.array(matplotlib.colors.to_rgb(BG1))
    ax.imshow(c0 * (1 - t) + c1 * t, extent=(0, W, 0, H), origin="upper", zorder=0)

    # Text block, left.
    ax.text(
        1.0,
        6.55,
        "The Bottleneck\nWasn't the Experts",
        fontfamily="Geist",
        fontsize=58,
        fontweight="bold",
        color=INK,
        va="top",
        linespacing=1.12,
        zorder=3,
    )
    ax.text(
        1.0,
        3.85,
        "Gemma 4 MoE on TPU v6e   |   vLLM-TorchTPU",
        fontfamily="Geist Mono",
        fontsize=17,
        color="#8b8fb8",
        va="center",
        zorder=3,
    )

    # Four chips in a row, top right; their experts stay quiet (dim dots, a couple routed).
    rng = random.Random(7)
    x0, y0, cw, ch, gap = 9.9, 5.75, 1.25, 1.25, 0.23
    for r in range(1):
        for c in range(4):
            x, y = x0 + c * (cw + gap), y0 + r * (ch + gap)
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    cw,
                    ch,
                    boxstyle="round,pad=0,rounding_size=0.14",
                    fc=CHIP,
                    ec=CHIP_EDGE,
                    lw=1.6,
                    zorder=2,
                )
            )
            for i in range(4):
                for j in range(4):
                    px, py = x + 0.24 + i * 0.255, y + 0.24 + j * 0.255
                    lit = rng.random() < 0.08
                    col = rng.choice(EXPERTS[1:]) if lit else "#33385a"
                    ax.add_patch(
                        plt.Circle(
                            (px, py), 0.07 if lit else 0.055, color=col, alpha=0.85, zorder=3
                        )
                    )
    ax.text(
        x0,
        y0 - 0.32,
        "experts",
        fontfamily="Geist Mono",
        fontsize=13,
        color="#6f7399",
        va="top",
        zorder=3,
    )

    # Decode-attention tiles, bottom right: 8,192 positions computed per sequence, ~300 real.
    tx, tw, th, tgap, ty0 = 9.9, 5.69, 0.27, 0.14, 1.75
    for k in range(8):
        y = ty0 + k * (th + tgap)
        live = rng.randint(220, 420) / 8192 * tw
        ax.add_patch(
            FancyBboxPatch(
                (tx, y),
                tw,
                th,
                boxstyle="round,pad=0,rounding_size=0.05",
                fc="#262a44",
                ec="none",
                zorder=2,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (tx, y),
                live,
                th,
                boxstyle="round,pad=0,rounding_size=0.05",
                fc="#a5a8ff",
                ec="none",
                zorder=3,
            )
        )
    ax.text(
        tx,
        ty0 - 0.32,
        "attention: 8,192 computed, ~300 needed",
        fontfamily="Geist Mono",
        fontsize=13,
        color="#a5a8ff",
        va="top",
        zorder=3,
    )

    out = ROOT / "docs" / "figures" / "cover.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
