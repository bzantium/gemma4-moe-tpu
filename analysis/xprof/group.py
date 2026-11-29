import collections
import json
import re
import sys

r = json.load(open(sys.argv[1]))


def shape(h):
    m = re.match(r"%\S+ = (\S+?)[{ ]", h)
    return m.group(1) if m else ""


G = collections.defaultdict(lambda: {"n": 0, "us": 0, "flops": 0, "bytes": 0, "ex": ""})
for o in r["ops"]:
    src = o["source"].split("site-packages/")[-1]
    tf = re.sub(r"\d+", "#", str(o["tf_op"]))[:60]
    base = re.sub(r"[.\d]+$", "", o["op"])
    k = (o["cat"], base[:40], tf, src, shape(o["hlo"]))
    g = G[k]
    g["n"] += o["n_per_step"]
    g["us"] += o["self_us_per_step"]
    g["flops"] += o["flops"] * o["n_per_step"]
    g["bytes"] += o["bytes"] * o["n_per_step"]
    g["ex"] = o["op"]
tot = sum(g["us"] for g in G.values())
print("total us", tot, "step", r["decode_step_ms"])
for k, g in sorted(G.items(), key=lambda kv: -kv[1]["us"])[
    : int(sys.argv[2]) if len(sys.argv) > 2 else 70
]:
    bw = g["bytes"] / (g["us"] * 1e-6) / 1e9 if g["us"] else 0
    print(
        "{:7.1f} {:4.1f}% n={:5.1f} avg={:6.2f} bw={:6.0f} | {}".format(
            g["us"],
            100 * g["us"] / tot,
            g["n"],
            g["us"] / g["n"] if g["n"] else 0,
            bw,
            " | ".join(map(str, k)),
        )
    )
