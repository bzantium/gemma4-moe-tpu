# Sprint archive

The exact scripts that ran the experiments during the sprint, kept so every raw result can be
traced to the flags that produced it. They are not maintained and assume the VM layout of that
week (a home directory with `run*.sh`, a venv in `~/venv`, results in `~/res`).

- `vm/queues/`: one file per queue of runs on a VM. Each line `X "<env>" "<presets>" <run name> <flags>`
  is one server start; search for a run name to find its flags.
- `vm/cloudshell/`: the per-run driver (`run*.sh`: start the server, warm pass, sweep, GSM8K) and the
  Cloud Shell watchers that created VMs and downloaded results.
- `vm/boot*.sh`, `vm/mk.sh`, `vm/queue.sh`: VM bootstrap.
- `experiment_log.md`: the working log, as it was at the end of the sprint.

To run the final configuration yourself, use the README quickstart or [docs/guide.md](../../docs/guide.md)
instead.
