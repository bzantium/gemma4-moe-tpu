"""Turn docs/blog.md into the Jekyll post for bzantium.github.io.

  python3 analysis/blog2post.py SITE_DIR [SITE_DIR ...]

Writes SITE_DIR/_posts/2026-11-30-gemma4-moe-tpu.md: front matter, the draft's H1 and
draft note dropped, and every `![alt](figures/x.png)` turned into the site's light/dark picture pair
under /img/posts/20261130/ (the PNGs are copied over; a figure that does not exist yet is skipped).
HTML comments (`<!-- FINAL -->`, `<!-- FIGURE -->`) stay; they do not render.
"""

import pathlib
import re
import shutil
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
SRC = REPO / "docs" / "blog.md"
FIG = REPO / "docs" / "figures"
POST = "_posts/2026-11-30-gemma4-moe-tpu.md"
IMG = "img/posts/20261130"

FRONT = """---
title: "The Bottleneck Wasn't the Experts"
subtitle: "Serving Gemma 4 MoE on TPU v6e with vLLM-TorchTPU"
description: "Serving Gemma 4 26B-A4B on a TPU v6e-4: why FP8 is the slow format on v6e, how a broken MTP drafter was fixed, and how a profile found half of each decode step in masked attention."
date: 2026-11-30 09:00:00 +0900
image: /img/posts/20261130/cover.png
hide_cover: true  # the cover repeats the title; keep it for cards and link previews only
image_alt: "Four TPU chips with quiet experts, above decode-attention tiles that compute 8,192 positions for about 300 real tokens"
tags: [TPU, vLLM, MoE, Speculative Decoding, TorchTPU]
---
"""


def picture(alt: str, name: str) -> str:
    stem = pathlib.Path(name).stem
    return (
        f'<span class="only-light"><img src="/{IMG}/{stem}.png" alt="{alt}" loading="lazy"></span>'
        f'<span class="only-dark"><img src="/{IMG}/{stem}-dark.png" alt="{alt}" loading="lazy"></span>'
    )


def convert(text: str) -> tuple[str, list[str]]:
    lines = text.splitlines()
    while lines and (lines[0].startswith("# ") or lines[0].startswith(">") or not lines[0].strip()):
        lines.pop(0)
    out, used = [], []
    for line in lines:
        m = re.fullmatch(r"!\[(.*)\]\(figures/([\w\-]+\.png)\)", line.strip())
        if m:
            alt, name = m.groups()
            if not (FIG / name).exists():
                out.append(f"<!-- figure pending: {name} -->")
                continue
            used.append(name)
            out.append(picture(alt, name))
            continue
        out.append(line)
    return FRONT + "\n".join(out) + "\n", used


def main() -> None:
    body, used = convert(SRC.read_text())
    for site in map(pathlib.Path, sys.argv[1:]):
        (site / POST).write_text(body)
        for name in used:
            stem = pathlib.Path(name).stem
            for suffix in ("", "-dark"):
                f = FIG / f"{stem}{suffix}.png"
                if f.exists():
                    shutil.copy2(f, site / IMG / f.name)
        print("wrote", site / POST, "figures:", used)


if __name__ == "__main__":
    main()
