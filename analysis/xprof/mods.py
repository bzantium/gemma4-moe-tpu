import collections
import sys

sys.path.insert(0, sys.argv[2])
import xplane_pb2

xs = xplane_pb2.XSpace()
xs.ParseFromString(open(sys.argv[1], "rb").read())
p = [p for p in xs.planes if p.name == "/device:TPU:0"][0]
sm = {k: v.name for k, v in p.stat_metadata.items()}
L = {l.name: l for l in p.lines}
mods = L["XLA Modules"]
c = collections.defaultdict(list)
for e in mods.events:
    c[p.event_metadata[e.metadata_id].name].append(e.duration_ps / 1e9)
for k, v in sorted(c.items(), key=lambda kv: -sum(kv[1])):
    v2 = sorted(v)
    print(
        "%-70s n=%5d tot=%8.1fms med=%.3f min=%.3f max=%.3f"
        % (k[:70], len(v), sum(v), v2[len(v) // 2], v2[0], v2[-1])
    )
# sample op metadata stats
ops = L["XLA Ops"]
e = ops.events[1000]
md = p.event_metadata[e.metadata_id]
print(
    "OP",
    md.name,
    md.display_name,
    [
        (sm[s.metadata_id], s.WhichOneof("value"), str(getattr(s, s.WhichOneof("value")))[:200])
        for s in md.stats
    ],
)
print(
    "EVSTATS", [(sm[s.metadata_id], str(getattr(s, s.WhichOneof("value")))[:100]) for s in e.stats]
)
e = mods.events[100]
md = p.event_metadata[e.metadata_id]
print(
    "MOD",
    md.name,
    [(sm[s.metadata_id], str(getattr(s, s.WhichOneof("value")))[:100]) for s in md.stats],
    [(sm[s.metadata_id], str(getattr(s, s.WhichOneof("value")))[:100]) for s in e.stats],
)
print(sorted(set(sm.values())))
