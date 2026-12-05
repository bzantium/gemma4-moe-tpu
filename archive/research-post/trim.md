# Trim after the post is final

The post ([The Bottleneck Wasn't the Experts](https://bzantium.github.io/posts/gemma4-moe-tpu/),
`_posts/2026-11-30-gemma4-moe-tpu.md`) is published, so this repo is cut down to what a reader needs
to check and rerun it. Nothing here rewrites history; deleted files stay in git history.

## Reference trace

Links from the post into the repo: the repo root, and three paths in "Try it yourself":
`patches/patch_mtp_head.sh`, `patches/patch_int8_ckpt.py`, `patches/rpa_decode_blocks_patch.py`.
All four stay. The post's figures are copies in the blog (`/img/posts/20261130/`), made from
`docs/figures/` by `analysis/plots.py` and `analysis/animations.py`.

| Post section | Numbers and figures | Table | Raw | Script |
|---|---|---|---|---|
| The setup | layouts, `mxu_tiles` | `results/warm_runs.tsv`, `run_details.tsv` | `raw/01`, `03`, `04`, `05`; `results/v6e-4/` | `benchmarks/sweep.py`, `scripts/run_suite.sh`; `plots.py diag_mxu` |
| Surprise one: FP8 is the slow format | weight formats, `journey_v6e4`, the step breakdown | `results/stage3.tsv` (`w4x-*`, `w8x-*`), `results/xprof/` | `raw/06`, `07`; `results/xprof/` | `analysis/stage3.py`, `analysis/xprof/`, `plots.py fig_journey` |
| Making the drafter draft | acceptance before and after the head fix | `results/v6e-1/`, `mtp_acceptance.tsv` | `raw/02`, `results/v6e-1/` | `patches/patch_mtp_head.sh` |
| Surprise two: masked attention | `attention_block_anim`, `attention_fix_v6e4`, `sliding_window`, verify-pass timings, #3878 A/B | `stage3.tsv` (`w4k-*`), `rpa_ab.tsv`, `results/kernels/` | `raw/08`, `09`, `13`, `15` | `patches/rpa_decode_blocks_patch.py`, `benchmarks/kernels/`, `animations.py`, `plots.py` |
| The fix changed the MTP answer | `mtp_after_fix_v6e4`, `token_buckets` | `stage3.tsv` (`w4k-*mtp*`) | `raw/09`, `11`, `12` | `plots.py fig_mtp_after_fix`, `diag_buckets` |
| Where it ended up | `final_sharegpt_v6e4`, final table, GSM8K | `final_sharegpt.tsv`, `stage3.tsv` (`w4k-i8-best*`) | `raw/10`, `11`, `12`, `14` | `benchmarks/gsm8k.py`, `plots.py fig_final` |
| Try it yourself | the three patches, the block run as written | | `raw/14/res/tryit` | `patches/` |

Every raw folder feeds a table in `docs/results.md`, so all raw results stay. The flags behind each
run name are in `archive/sprint/run_commands.sh` (moved, see below), which `results/README.md`
links for that purpose.

## Table

| Path | Files | Size | Decision | Reason |
|---|---:|---:|---|---|
| `README.md`, `LICENSE`, `pyproject.toml`, `.gitignore`, `.gitattributes` | 5 | | keep | README gets a "What's here" map |
| `patches/` | 4 | 9.8 KB | keep | linked from the post's "Try it yourself" and the README |
| `benchmarks/` | 6 | 32.6 KB | keep | the sweep, GSM8K and kernel benchmarks behind every table |
| `scripts/` | 6 | 13.0 KB | keep | VM setup, serving and the suite driver (`docs/guide.md`) |
| `tests/` | 2 | 9.1 KB | keep | pipeline and script tests |
| `analysis/` (summary, stage3, report, plots, plot_style, animations, cover, export_figures) | 8 | 74 KB | keep | tables, figures, the cover and the copy into the blog |
| `analysis/xprof/` agg2, group, mdtables, report, skew, view.sh, xplane.proto, xplane_pb2 | 8 | | keep | `results/xprof/README.md` and `ANALYSIS.md` name them |
| `analysis/xprof/agg.py`, `inv.py`, `mods.py` | 3 | 7.4 KB | delete | first trace parsers, superseded by `agg2.py`; nothing links them |
| `docs/results.md`, `docs/guide.md`, `docs/known_issues.md` | 3 | | keep | results.md is never archived; the README links the other two |
| `docs/fonts/` | 7 | 165 KB | keep | the figure scripts load them (OFL) |
| `docs/figures/` post and README figures (light, dark, animation) | 24 | 2.52 MB | keep | used by the post (blog copies) and the README |
| `docs/figures/cover.png` | 1 | 214 KB | keep | the chosen cover (the blog's `cover-blocks.png`) |
| `docs/figures/cover_blocks.png` | 1 | 214 KB | delete | byte-identical to `cover.png` |
| `docs/figures/cover_grid.png`, `cover_ring.png`, `cover_sheet.png` | 3 | 575 KB | delete | unchosen candidates and their contact sheet; `analysis/cover.py` redraws them |
| `results/*.tsv`, `results/README.md` | 7 | | keep | the tables behind `docs/results.md` |
| `results/v6e-1/`, `results/v6e-4/`, `results/kernels/` | 13 | 64 KB | keep | cited in `docs/results.md` |
| `results/xprof/` | 23 | 2.11 MB | keep | the post names the profiles; the step breakdown comes from them |
| `results/raw/01`..`15` | 819 | 5.98 MB | keep | each folder feeds a table in `docs/results.md`. 188 files are repeated across folders (a later download of one VM includes the earlier files); kept, since `stage3.py` rebuilds a stage from one folder |
| `archive/sprint/` (run_commands.sh, experiment_log.md, v6e4_run_log.md, static_verify_patch.py) | 4 | 108 KB | archive | moved to `archive/research-post/`: the flags of every run and the working log |
| `archive/sprint/README.md` | 1 | 2 KB | archive | becomes `archive/research-post/INDEX.md` |
| `docs/trim.md` (this file) | 1 | | archive | moved to `archive/research-post/` once applied |

## Counts

| | Files | Size |
|---|---:|---:|
| Before | 947 | 12.15 MB |
| Deleted | 7 | 0.80 MB |
| Moved to `archive/research-post/` | 5 (+ this table) | 0.11 MB |
| After | 941 | 11.36 MB |

Links fixed by the move: `results/README.md` and `docs/results.md` (twice) pointed at
`archive/sprint/`; `results/xprof/README.md` named a script that was never committed
(`archive/sprint/vm/cloudshell/run4x.sh`), now the `prof` preset in `run_commands.sh`.

## Found while tracing (not changed here)

- `python analysis/summary.py` on main is not a no-op: the AUTO tables in `docs/results.md` lack
  the `w4k-i8-best*`, `w4k-i8-fix-mtp3*` and `w4k-i8-fixb` rows that `results/stage3.tsv` has (the
  hand-written "Final configuration" table quotes them). Regenerating adds 34 lines and changes no
  existing number. Left for the owner, since it changes `docs/results.md`.

## Verify (on the `trim` branch)

- `pytest -q`: 23 passed. `ruff check .`: clean. `ruff format --check .`: `analysis/animations.py`
  would be reformatted, the same as on main.
- Secret check (the research-repo template's `check_secrets.sh` patterns): none. A scan of all
  history for personal paths, tokens and keys found only `/home/user` (the TPU VM's user) in
  benchmark settings and logs.
- Reproduce dry-run: `bash -n` on every script in `scripts/` and `patches/`, `py_compile` on
  `patches/` and `benchmarks/`, `benchmarks/sweep.py --help`.
- `analysis/summary.py`: the same 34 added rows as on main (see above), nothing else.
- Links: every relative link and anchor in the repo's Markdown resolves; the post's four paths
  (root, the three patches) exist on the branch.
