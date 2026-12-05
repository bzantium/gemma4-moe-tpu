# Archive: the TorchTPU Sprint 2026 runs

Kept so every raw result can be traced to the flags that produced it. Nothing here is maintained or
meant to be run; to run the final configuration, use the README quickstart or
[docs/guide.md](../../docs/guide.md).

| File | What it is | Why kept |
|---|---|---|
| `run_commands.sh` | every server start of the sprint: the per-run drivers (start the server, warm pass, sweep, GSM8K), then the queues; each line `X "<env>" "<presets>" <run name> <flags>` is one server start | the flags of every run name in `results/` (search for the name) |
| `experiment_log.md` | the working log as it was at the end of the sprint; its `archive/sprint/vm/` paths refer to scripts now in `run_commands.sh` or VM setup | the order things were tried, for an update of the post |
| `v6e4_run_log.md` | notes from the first v6e-4 runs (which layouts started, and why not) | the failures table in `docs/results.md` |
| `static_verify_patch.py` | `TPU_SPEC_STATIC_VERIFY_Q_LEN`, MTP verify windows in the static RPA pass; measured and left off | cited in `docs/results.md` |
| `trim.md` | the keep, archive and delete table of the post-final trim | the decisions behind the current layout |

History was rewritten on 2026-12-05 to remove personal emails from commit metadata (author and committer now the GitHub noreply address); `commit-map-2026-12-05.txt` maps old commit SHAs (as in raw `_meta.git_sha` and older notes) to new ones.
