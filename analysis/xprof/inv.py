import sys
import time

sys.path.insert(0, sys.argv[2])
import xplane_pb2

t = time.time()
xs = xplane_pb2.XSpace()
xs.ParseFromString(open(sys.argv[1], "rb").read())
print("parse s", time.time() - t, "hosts", list(xs.hostnames))
for p in xs.planes:
    print(
        "PLANE",
        p.id,
        p.name,
        "nmeta",
        len(p.event_metadata),
        "stats",
        [(p.stat_metadata[s.metadata_id].name) for s in p.stats][:20],
    )
    for l in p.lines:
        if l.events:
            d = (l.events[-1].offset_ps + l.events[-1].duration_ps - l.events[0].offset_ps) / 1e9
        else:
            d = 0
        print(
            "   LINE",
            l.id,
            repr(l.name),
            repr(l.display_name),
            "n",
            len(l.events),
            f"span_ms {d:.1f}",
        )
