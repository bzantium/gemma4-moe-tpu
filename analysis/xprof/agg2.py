"""Per-decode-cycle device op aggregation. Usage: agg2.py <xplane> <tooldir> <outprefix> [main_program_substr]"""

import bisect
import collections
import json
import re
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
pid2name = {}
meta = {}
for k, md in p.event_metadata.items():
    d = {
        sm[s.metadata_id]: sv(s)
        for s in md.stats
        if sm[s.metadata_id] not in ("memory_access_breakdown", "source_stack")
    }
    d["name"] = md.name
    d["display"] = md.display_name
    meta[k] = d
mods = L["XLA Modules"]
mev = sorted(
    (e.offset_ps, e.offset_ps + e.duration_ps, meta[e.metadata_id]["name"]) for e in mods.events
)
for s, e, n in mev:
    m = re.search(r"\((\d+)\)$", n)
    if m:
        pid2name[int(m.group(1))] = n
prog = collections.defaultdict(list)
for s, e, n in mev:
    prog[n].append((e - s) / 1e9)
# forward programs = ir_ops rms_norm... (model forward); pick the one with most total time as main decode program
fwd = [n for n in prog if "rms_norm_to_copy" in n or "ir_ops" in n]
main = max(fwd, key=lambda n: sum(prog[n]))
med = statistics.median(prog[main])
mstarts = [(s, e) for s, e, n in mev if n == main and abs((e - s) / 1e9 - med) < 0.15 * med]
# cycles: from a decode main start to the next main-like (any fwd program) start
fstarts = [s for s, e, n in mev if n in fwd]
cyc = []
for s, e in mstarts:
    i = bisect.bisect_right(fstarts, s)
    if i < len(fstarts):
        nxt = fstarts[i]
        # require next fwd program to be decode main too
        cyc.append((s, nxt))
per = [(b - a) / 1e9 for a, b in cyc]
pmed = statistics.median(per)
cyc = [(a, b) for a, b in cyc if (b - a) / 1e9 < 1.3 * pmed]
# drop cycles containing other fwd programs (prefill)
otherf = sorted(s for s, e, n in mev if n in fwd and n != main)
cyc = [
    (a, b)
    for a, b in cyc
    if not any(
        a < x < b for x in otherf[bisect.bisect_left(otherf, a) : bisect.bisect_left(otherf, a) + 1]
    )
]
nc = len(cyc)
cstarts = [a for a, b in cyc]


def incyc(s):
    i = bisect.bisect_right(cstarts, s) - 1
    return i if i >= 0 and s < cyc[i][1] else -1


# per-cycle program time
progc = collections.defaultdict(float)
progn = collections.defaultdict(int)
for s, e, n in mev:
    if incyc(s) >= 0:
        progc[n] += e - s
        progn[n] += 1


def collect(line):
    agg = collections.defaultdict(lambda: [0, 0])
    evs = sorted((e.offset_ps, e.offset_ps + e.duration_ps, e.metadata_id) for e in line.events)
    stack = []
    cov = 0
    collections.defaultdict(int)
    for s, e, m in evs:
        ci = incyc(s)
        if ci < 0:
            continue
        while stack and stack[-1][1] <= s:
            stack.pop()
        if stack:
            agg[stack[-1][2]][1] -= e - s
        else:
            cov += e - s
        agg[m][0] += 1
        agg[m][1] += e - s
        stack.append((s, e, m))
    return agg, cov


agg, cov = collect(L["XLA Ops"])
res = {
    "file": sys.argv[1],
    "main": main,
    "main_med_ms": med,
    "n_main": len(prog[main]),
    "n_cycles": nc,
    "cycle_ms": sum(b - a for a, b in cyc) / nc / 1e9,
    "cycle_med_ms": pmed,
    "op_busy_ms": cov / nc / 1e9,
    "programs_per_cycle": {
        n: {"ms": progc[n] / nc / 1e9, "n": progn[n] / nc}
        for n in sorted(progc, key=lambda n: -progc[n])
    },
    "all_programs": {
        n: {"n": len(v), "tot_ms": sum(v), "med_ms": statistics.median(v)}
        for n, v in sorted(prog.items(), key=lambda kv: -sum(kv[1]))
    },
}
res["module_busy_ms"] = sum(v["ms"] for v in res["programs_per_cycle"].values())
rows = []
for m, (c, t) in agg.items():
    d = meta[m]
    rows.append(
        {
            "op": d["display"] or d["name"][:80],
            "hlo": d["name"][:600],
            "cat": d.get("hlo_category", ""),
            "tf_op": str(d.get("tf_op", "")),
            "source": str(d.get("source", "")).split("site-packages/")[-1],
            "program": pid2name.get(d.get("program_id"), str(d.get("program_id"))),
            "n_per_step": c / nc,
            "self_us_per_step": t / nc / 1e6,
            "avg_us": t / c / 1e6 if c else 0,
            "flops": d.get("flops", 0),
            "bytes": d.get("bytes_accessed", 0),
        }
    )
rows.sort(key=lambda r: -r["self_us_per_step"])
res["ops"] = rows
aagg, _ = collect(L["Async XLA Ops"])
res["async_ops"] = sorted(
    [
        {
            "op": meta[m]["display"],
            "hlo": meta[m]["name"][:300],
            "n_per_step": c / nc,
            "us_per_step": t / nc / 1e6,
        }
        for m, (c, t) in aagg.items()
    ],
    key=lambda r: -r["us_per_step"],
)
json.dump(res, open(out + ".json", "w"), indent=1)
print(
    json.dumps(
        {k: v for k, v in res.items() if k not in ("ops", "async_ops", "all_programs")}, indent=1
    )
)
