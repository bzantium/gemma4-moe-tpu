"""Copy the figures a blog post uses from docs/figures/ into the Jekyll site.

  python3 analysis/export_figures.py SITE_DIR

Reads SITE_DIR/_posts/2026-11-30-gemma4-moe-tpu.md, finds every /img/posts/20261130/NAME.png it
links (light and dark), and copies the matching file from docs/figures/ when one exists.
"""

import pathlib
import re
import shutil
import sys

FIG = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
POST = "_posts/2026-11-30-gemma4-moe-tpu.md"
IMG = "img/posts/20261130"


def main() -> None:
    site = pathlib.Path(sys.argv[1])
    names = sorted(set(re.findall(rf"/{IMG}/([\w\-]+\.png)", (site / POST).read_text())))
    copied = [n for n in names if (FIG / n).exists()]
    for n in copied:
        shutil.copy2(FIG / n, site / IMG / n)
    print(f"copied {len(copied)} of {len(names)} figures to {site / IMG}")


if __name__ == "__main__":
    main()
