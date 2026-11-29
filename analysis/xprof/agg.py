"""Aggregate device ops per program for one rank xplane. Usage: agg.py <xplane> <tooldir> <outprefix>"""

import collections
import json
import statistics
import sys

sys.path.insert(0, sys.argv[2])
import xplane_pb2

xs = xplane_pb2.XSpace()
xs.ParseFromString(open(sys.argv[1], "rb").read())
out = sys.argv[3]
p = [p for p in xs.planes if p.name == "/device:TPU:0"][0]
sm = {k: v.name for k, v in p.stat_metadata.items()}


def sv(s):
    w = s.WhichOneof("value")
    v = getattr(s, w)
    if w == "ref_value":
        return p.stat_metadata[v].name
    return v


L = {l.name: l for l in p.lines}
meta = {}
for k, md in p.event_metadata.items():
    d = {
        sm[s.metadata_id]: sv(s) for s in md.stats if sm[s.metadata_id] != "memory_access_breakdown"
    }
    d["name"] = md.name
    d["display"] = md.display_name
    meta[k] = d
mods = L["XLA Modules"]
t0 = mods.timestamp_ns
mev = [(e.offset_ps, e.offset_ps + e.duration_ps, e.metadata_id, e) for e in mods.events]
# program stats
prog = collections.defaultdict(list)
for s, e, m, _ in mev:
    prog[meta[m]["name"]].append((e - s) / 1e9)
progs = sorted(prog.items(), key=lambda kv: -sum(kv[1]))
res = {
    "programs": [
        {
            "name": k,
            "n": len(v),
            "tot_ms": sum(v),
            "med_ms": statistics.median(v),
            "min_ms": min(v),
            "max_ms": max(v),
        }
        for k, v in progs
    ]
}
main = progs[0][0]
# step windows of main program: keep all, but separate "decode-like" = durations within 10% of median
md_ = statistics.median(prog[main])
win = [(s, e) for s, e, m, _ in mev if meta[m]["name"] == main]
dec = [(s, e) for s, e in win if abs((e - s) / 1e9 - md_) < 0.1 * md_]
res["main"] = main
res["main_med_ms"] = md_
res["n_steps"] = len(win)
res["n_decode_like"] = len(dec)
# all module windows sorted for gap analysis
allw = sorted((s, e, meta[m]["name"]) for s, e, m, _ in mev)
busy = sum(e - s for s, e, _ in allw) / 1e9
span = (allw[-1][1] - allw[0][0]) / 1e9
res["span_ms"] = span
res["module_busy_ms"] = busy
# inter-module gaps
gaps = [(allw[i + 1][0] - allw[i][1]) / 1e9 for i in range(len(allw) - 1)]
res["gap_total_ms"] = sum(g for g in gaps if g > 0)
# ops: assign to decode windows
import bisect

starts = [s for s, e in dec]


def collect(line):
    agg = collections.defaultdict(lambda: [0, 0.0])  # count, self ps
    evs = sorted((e.offset_ps, e.offset_ps + e.duration_ps, e.metadata_id) for e in line.events)
    # self time via stack
    stack = []
    covered = 0
    for s, e, m in evs:
        i = bisect.bisect_right(starts, s) - 1
        if i < 0 or s >= dec[i][1]:
            continue
        while stack and stack[-1][1] <= s:
            stack.pop()
        if stack:
            agg[stack[-1][2]][1] -= e - s  # subtract child from parent
        else:
            covered += e - s
        agg[m][0] += 1
        agg[m][1] += e - s
        stack.append((s, e, m))
    return agg, covered


agg, cov = collect(L["XLA Ops"])
nd = len(dec)
dect = sum(e - s for s, e in dec)
res["decode_step_ms"] = dect / nd / 1e9
res["op_covered_ms_per_step"] = cov / nd / 1e9
rows = []
for m, (c, t) in agg.items():
    d = meta[m]
    rows.append(
        {
            "op": d["display"] or d["name"][:80],
            "hlo": d["name"][:400],
            "cat": d.get("hlo_category", ""),
            "tf_op": d.get("tf_op", ""),
            "source": d.get("source", ""),
            "n_per_step": c / nd,
            "self_us_per_step": t / nd / 1e6,
            "avg_us": t / c / 1e6 if c else 0,
            "flops": d.get("flops", 0),
            "bytes": d.get("bytes_accessed", 0),
        }
    )
rows.sort(key=lambda r: -r["self_us_per_step"])
for r in rows:
    if r["avg_us"] > 0:
        r["tflops"] = r["flops"] / (r["avg_us"] * 1e-6) / 1e12
        r["gbps"] = r["bytes"] / (r["avg_us"] * 1e-6) / 1e9
aagg, acov = collect(L["Async XLA Ops"])
arows = []
for m, (c, t) in aagg.items():
    d = meta[m]
    arows.append(
        {
            "op": d["display"] or d["name"][:80],
            "hlo": d["name"][:300],
            "cat": d.get("hlo_category", ""),
            "n_per_step": c / nd,
            "us_per_step": t / nd / 1e6,
            "avg_us": t / c / 1e6,
            "bytes": d.get("bytes_accessed", 0),
        }
    )
arows.sort(key=lambda r: -r["us_per_step"])
res["ops"] = rows
res["async_ops"] = arows
# other programs per decode step (sampling etc.)
json.dump(res, open(out + ".json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("ops", "async_ops")}, indent=1)[:3000])
print("n ops", len(rows), "sum self ms/step", sum(r["self_us_per_step"] for r in rows) / 1e3)
for r in rows[:60]:
    print(
        "%8.1f us  n=%5.1f avg=%7.2f %-14s %-45s %-30s %s"
        % (
            r["self_us_per_step"],
            r["n_per_step"],
            r["avg_us"],
            r["cat"][:14],
            r["op"][:45],
            str(r["tf_op"])[:30],
            r["source"].split("site-packages/")[-1][:60],
        )
    )
print("ASYNC")
for r in arows[:15]:
    print(
        "%8.1f us  n=%5.1f avg=%7.2f %-14s %s"
        % (r["us_per_step"], r["n_per_step"], r["avg_us"], r["cat"][:14], r["op"][:80])
    )
