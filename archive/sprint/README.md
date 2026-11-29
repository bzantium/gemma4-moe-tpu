# Sprint archive (TorchTPU Sprint 2026)

Kept so every raw result can be traced to the flags that produced it. Nothing here is maintained or
meant to be run; to run the final configuration, use the README quickstart or
[docs/guide.md](../../docs/guide.md).

- `run_commands.sh`: every server start of the sprint. The per-run drivers (start the server, warm
  pass, sweep, GSM8K) come first, then the queues: each line `X "<env>" "<presets>" <run name>
  <flags>` is one server start. Search for a run name to find its flags.
- `experiment_log.md`: the working log, as it was at the end of the sprint. Paths under
  `archive/sprint/vm/` in it refer to scripts that are now in `run_commands.sh` or were VM setup.
- `v6e4_run_log.md`: notes from the first v6e-4 runs (which layouts started, and why not).
- `static_verify_patch.py`: `TPU_SPEC_STATIC_VERIFY_Q_LEN`, MTP verify windows in the static RPA
  pass. Measured and left off (docs/results.md).
