"""Terminal dashboard for the sprint's Cloud TPU VMs and queued resources.

Usage:
  python3 scripts/vm/tpuwatch.py            # one snapshot
  python3 scripts/vm/tpuwatch.py -i 1       # redraw every second (Ctrl-C to quit)
  python3 scripts/vm/tpuwatch.py --no-ssh   # cloud state only (fast)

For every node it shows zone, chips, provisioning (spot / flex / on-demand) and state. For READY
nodes it also ssh-es in (in parallel) and shows the run4x.sh row being served, how long the server
has been up, the last lines of ~/res/status and free disk.

gcloud and ssh take seconds per call, so in -i mode they run in background threads (cloud state every
--cloud-every s, each VM every --ssh-every s, over a reused ssh connection) and the screen redraws from
that cache every -i seconds; the clock and server uptime tick locally and each block shows its age. The ssh user is $TPU_SSH_USER (or --user);
without one, gcloud's default user is used.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

C = {"g": "\033[32m", "y": "\033[33m", "r": "\033[31m", "b": "\033[1m", "d": "\033[2m", "x": "\033[0m"}
STATE_COLOR = {"READY": "g", "ACTIVE": "g", "CREATING": "y", "PROVISIONING": "y", "WAITING_FOR_RESOURCES": "y",
               "PREEMPTED": "r", "DELETING": "r", "FAILED": "r", "SUSPENDED": "r"}

REMOTE = r"""
row=$(ps -eo args | grep "[r]un4x.sh" | head -1 | awk '{print $3}')
up=$(ps -eo etimes,args | grep "[v]llm serve" | head -1 | awk '{print $1}')
health=$(curl -sf -m 2 localhost:8000/health >/dev/null && echo up || echo -)
echo "ROW ${row:--}"; echo "UP ${up:--}"; echo "HEALTH $health"
echo "DISK $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)"
grep -v -e " warm_line" -e " end_line" -e "(moved" ~/res/status 2>/dev/null | tail -4 | sed 's/^/ST /'
"""


def sh(cmd: list[str], timeout: int = 60) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


def cloud() -> tuple[list[dict], list[dict]]:
    with ThreadPoolExecutor(2) as ex:
        n = ex.submit(sh, ["gcloud", "compute", "tpus", "tpu-vm", "list", "--zone=-", "--format=json"])
        q = ex.submit(sh, ["gcloud", "alpha", "compute", "tpus", "queued-resources", "list", "--zone=-", "--format=json"])
        nodes, qrs = n.result(), q.result()
    return json.loads(nodes or "[]"), json.loads(qrs or "[]")


def probe(name: str, zone: str, user: str | None) -> dict:
    target = f"{user}@{name}" if user else name
    out = sh(["gcloud", "compute", "tpus", "tpu-vm", "ssh", target, f"--zone={zone}",
              "--ssh-flag=-o ConnectTimeout=10 -o ControlMaster=auto -o ControlPersist=10m "
              f"-o ControlPath={os.path.expanduser('~/.ssh')}/tpuwatch-%C", "--command", REMOTE], timeout=45)
    info: dict = {"status": []}
    for line in out.splitlines():
        key, _, val = line.partition(" ")
        if key == "ST":
            info["status"].append(val)
        elif key in ("ROW", "UP", "HEALTH", "DISK"):
            info[key.lower()] = val
    return info


def col(text: str, c: str) -> str:
    return f"{C[c]}{text}{C['x']}" if sys.stdout.isatty() else text


def fmt_age(sec: str) -> str:
    if not sec.isdigit():
        return "-"
    s = int(sec)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def nodes_rows(nodes: list[dict]) -> list[dict]:
    rows = []
    for n in nodes:
        parts = n["name"].split("/")
        sched = n.get("schedulingConfig") or {}
        prov = "flex" if n.get("queuedResource") else ("spot" if sched.get("spot") or sched.get("preemptible") else "on-demand")
        rows.append({"name": parts[-1], "zone": parts[3], "type": n.get("acceleratorType", "?"), "prov": prov,
                     "state": n.get("state", "?")})
    return rows


def ago(t: float | None) -> str:
    return "" if t is None else col(f"({int(time.time() - t)}s ago)", "d")


def view(rows: list[dict], qrs: list[dict], infos: dict, t_cloud: float | None) -> str:
    out = [col(f"TPU VMs  {time.strftime('%H:%M:%S')}", "b") + "  " + ago(t_cloud)]
    out.append(f"{'NAME':<14}{'ZONE':<20}{'TYPE':<8}{'PROV':<10}{'STATE':<12}{'SERVING':<28}{'UP':>8}  {'HTTP':<5}{'DISK':>6}")
    for r in sorted(rows, key=lambda r: (r["state"] != "READY", r["name"])):
        i, t_probe = infos.get(r["name"] + r["zone"], ({}, None))
        disk = i.get("disk", "")
        disk_s = f"{disk}G" if disk else ""
        if disk.isdigit() and int(disk) < 15:
            disk_s = col(f"{disk_s:>6}", "r")
        up = i.get("up", "")
        if up.isdigit() and t_probe:
            up = str(int(up) + int(time.time() - t_probe))
        state = col(f"{r['state']:<12}", STATE_COLOR.get(r["state"], "d"))
        out.append(f"{r['name']:<14}{r['zone']:<20}{r['type']:<8}{r['prov']:<10}{state}"
                   f"{i.get('row', ''):<28}{fmt_age(up) if i else '':>8}  {i.get('health', ''):<5}{disk_s:>6}  {ago(t_probe)}")
        for s in i.get("status", []):
            out.append(col(f"    {s}", "d"))
    if not rows:
        out.append(col("  (none)", "d"))

    out.append("")
    out.append(col("Queued resources", "b"))
    out.append(f"{'NAME':<14}{'ZONE':<20}{'TYPE':<8}{'MODEL':<12}{'STATE'}")
    for q in sorted(qrs, key=lambda q: q["name"]):
        parts = q["name"].split("/")
        spec = ((q.get("tpu") or {}).get("nodeSpec") or [{}])[0].get("node", {})
        st = (q.get("state") or {}).get("state", "?")
        model = (q.get("provisioningModel") or ("spot" if "spot" in q else "")).lower().replace("_", "-")
        out.append(f"{parts[-1]:<14}{parts[3]:<20}{spec.get('acceleratorType', '?'):<8}{model:<12}"
                   f"{col(st, STATE_COLOR.get(st, 'd'))}")
    if not qrs:
        out.append(col("  (none)", "d"))
    return "\n".join(out)


def snapshot(user: str | None, ssh: bool) -> str:
    nodes, qrs = cloud()
    rows = nodes_rows(nodes)
    ready = [r for r in rows if r["state"] == "READY"] if ssh else []
    now = time.time()
    with ThreadPoolExecutor(max(1, len(ready))) as ex:
        infos = {r["name"] + r["zone"]: (i, now) for r, i in
                 zip(ready, ex.map(lambda r: probe(r["name"], r["zone"], user), ready))}
    return view(rows, qrs, infos, now)


class Live:
    """Background pollers feeding a cache that the screen redraws from."""

    def __init__(self, user: str | None, ssh: bool, cloud_every: int, ssh_every: int):
        self.user, self.ssh, self.cloud_every, self.ssh_every = user, ssh, cloud_every, ssh_every
        self.rows: list[dict] = []
        self.qrs: list[dict] = []
        self.t_cloud: float | None = None
        self.infos: dict = {}
        self.lock = threading.Lock()
        self.probing: set[str] = set()
        threading.Thread(target=self._cloud_loop, daemon=True).start()

    def _cloud_loop(self) -> None:
        while True:
            nodes, qrs = cloud()
            rows = nodes_rows(nodes)
            with self.lock:
                self.rows, self.qrs, self.t_cloud = rows, qrs, time.time()
                live = {r["name"] + r["zone"] for r in rows if r["state"] == "READY"}
                self.infos = {k: v for k, v in self.infos.items() if k in live}
            if self.ssh:
                for r in rows:
                    if r["state"] == "READY":
                        self._maybe_probe(r)
            time.sleep(self.cloud_every)

    def _maybe_probe(self, r: dict) -> None:
        key = r["name"] + r["zone"]
        with self.lock:
            last = self.infos.get(key, ({}, 0.0))[1] or 0.0
            if key in self.probing or time.time() - last < self.ssh_every:
                return
            self.probing.add(key)

        def run() -> None:
            info = probe(r["name"], r["zone"], self.user)
            with self.lock:
                self.infos[key] = (info, time.time())
                self.probing.discard(key)

        threading.Thread(target=run, daemon=True).start()

    def frame(self) -> str:
        with self.lock:
            if self.t_cloud is None:
                return col(f"TPU VMs  {time.strftime('%H:%M:%S')}  loading ...", "b")
            return view(list(self.rows), list(self.qrs), dict(self.infos), self.t_cloud)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--interval", type=float, default=0, help="redraw every N seconds (0 = one snapshot)")
    ap.add_argument("--cloud-every", type=int, default=10, help="seconds between gcloud list calls in -i mode")
    ap.add_argument("--ssh-every", type=int, default=15, help="seconds between ssh probes of each READY VM")
    ap.add_argument("--user", default=os.environ.get("TPU_SSH_USER"), help="ssh user on the TPU VMs")
    ap.add_argument("--no-ssh", action="store_true", help="skip the per-VM ssh probe")
    a = ap.parse_args()
    if not a.interval:
        print(snapshot(a.user, not a.no_ssh))
        return
    live = Live(a.user, not a.no_ssh, a.cloud_every, a.ssh_every)
    sys.stdout.write("\033[?25l")  # hide the cursor
    try:
        while True:
            text = live.frame() + col(f"\n\nredraw {a.interval:g}s, cloud {a.cloud_every}s, ssh {a.ssh_every}s; Ctrl-C to quit", "d")
            sys.stdout.write("\033[H" + text.replace("\n", "\033[K\n") + "\033[K\033[J")
            sys.stdout.flush()
            time.sleep(a.interval)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\n")


if __name__ == "__main__":
    main()
