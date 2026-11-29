import collections
import csv
import json
import re
import sys

CFGS = sys.argv[2:]
OUT = sys.argv[1]
COLL = (
    "all-reduce",
    "all-gather",
    "reduce-scatter",
    "all-to-all",
    "collective-permute",
    "async collective",
)


def semcat(o):
    pr = o["program"]
    c = o["cat"]
    op = o["op"]
    src = o["source"]
    o["tf_op"]
    h = o["hlo"]
    if "sample_from_logits" in pr or "uniform_" in pr or "substitute_placeholder" in pr:
        return "sampling"
    if "logits_processor" in pr:
        return "lm_head_logits"
    if any(c.startswith(x) for x in COLL) or op.startswith(
        ("all-reduce", "all-gather", "distributed_all", "reduce-scatter")
    ):
        return "collectives"
    if op.startswith("gmm_v2"):
        return "moe_gmm"
    if op.startswith("RPA"):
        return "attn_kernel"
    if (
        "fused_moe" in src
        or "moe_routing" in src
        or "router_topk" in src
        or re.search(r"models/gemma4\.py:2[0-4]\d", src)
        or (
            c == "convolution fusion"
            and ("[128,2816]" in re.sub(r"\{[^{}]*\}", "", h))
            and "[128,2816] " not in re.sub(r"\{[^{}]*\}", "", h).split(" = ")[1][:20]
            and re.search(r"\[\d+,128\]", re.sub(r"\{[^{}]*\}", "", h).split(" fusion(")[0])
        )
    ):
        return "moe_glue"
    if "quantized_matmul" in src:
        return "dense_linear" if c == "convolution fusion" else "dense_actquant"
    if c == "convolution fusion":
        return "dense_linear"
    if (
        "ragged_paged_attention" in src
        or "attention" in src
        or "rotary" in src
        or "core/quantization.py" in src
    ):
        return "attn_glue"
    if c in ("copy-start", "copy-done", "data formatting") or "copy" in op:
        return "other_copies"
    return "other_elementwise"


CATS = [
    "moe_gmm",
    "moe_glue",
    "dense_linear",
    "dense_actquant",
    "attn_kernel",
    "attn_glue",
    "collectives",
    "lm_head_logits",
    "sampling",
    "other_elementwise",
    "other_copies",
]


def sig(h):
    h = re.sub(r"\{[^{}]*\}", "", h)  # strip layouts
    m = re.match(r"%\S+ = (.*?) (fusion|custom-call|all-reduce|all-gather|\S+)\((.*?)\)", h)
    if not m:
        return re.sub(r"^%\S+ = ", "", h)[:100]
    outs = m.group(1)
    args = re.findall(r"([a-z0-9]+\[[\d,]*\])", m.group(3))
    return outs + " <- " + ",".join(args[:4])


def kind(o):
    base = re.sub(r"(\.\d+)+$", "", o["op"])
    base = re.sub(r"\.\d+(\.|$)", r"\1", base)
    if base.startswith("gmm_v2"):
        base = re.sub(r"(tn_\d+).*", r"\1", base)
    return (semcat(o), base[:60], sig(o["hlo"])[:120], o["source"][:70])


summary = {}
md = [""]
for cfg in CFGS:
    d = json.load(open(f"out/{cfg}.json"))
    cyc = d["cycle_ms"]
    busy = d["op_busy_ms"]
    cat = collections.Counter()
    catn = collections.Counter()
    K = collections.defaultdict(lambda: {"n": 0, "us": 0, "flops": 0, "bytes": 0})
    for o in d["ops"]:
        sc = semcat(o)
        cat[sc] += o["self_us_per_step"]
        catn[sc] += o["n_per_step"]
        k = kind(o)
        g = K[k]
        g["n"] += o["n_per_step"]
        g["us"] += o["self_us_per_step"]
        g["flops"] += o["flops"] * o["n_per_step"]
        g["bytes"] += o["bytes"] * o["n_per_step"]
    idle_in = d["main_med_ms"] * 1e3 - sum(
        o["self_us_per_step"] for o in d["ops"] if o["program"] == d["main"]
    )
    host = (cyc - d["module_busy_ms"]) * 1e3
    idle_other = (d["module_busy_ms"] - d["main_med_ms"]) * 1e3 - sum(
        o["self_us_per_step"] for o in d["ops"] if o["program"] != d["main"]
    )
    summary[cfg] = {
        "cycle_ms": cyc,
        "tok_s_decode": None,
        "main_ms": d["main_med_ms"],
        "cats_us": dict(cat),
        "cats_n": dict(catn),
        "idle_in_main_us": idle_in,
        "idle_in_other_programs_us": idle_other,
        "host_gap_us": host,
        "main": d["main"],
    }
    # per-kind TSV
    rows = []
    for k, g in K.items():
        avg = g["us"] / g["n"] if g["n"] else 0
        rows.append(
            {
                "cfg": cfg,
                "category": k[0],
                "kind": k[1],
                "signature": k[2],
                "source": k[3],
                "n_per_step": round(g["n"], 2),
                "us_per_step": round(g["us"], 2),
                "pct_cycle": round(100 * g["us"] / (cyc * 1e3), 2),
                "avg_us": round(avg, 3),
                "est_tflops": round(g["flops"] / (g["us"] * 1e-6) / 1e12, 2) if g["us"] else 0,
                "est_gbps": round(g["bytes"] / (g["us"] * 1e-6) / 1e9, 1) if g["us"] else 0,
            }
        )
    rows.sort(key=lambda r: -r["us_per_step"])
    with open(f"{OUT}/kinds_{cfg}.tsv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    # per-op raw TSV
    with open(f"{OUT}/ops_{cfg}.tsv", "w") as f:
        fl = [
            "category",
            "op",
            "cat",
            "n_per_step",
            "self_us_per_step",
            "avg_us",
            "flops",
            "bytes",
            "program",
            "tf_op",
            "source",
            "hlo",
        ]
        w = csv.writer(f, delimiter="\t")
        w.writerow(fl)
        for o in d["ops"]:
            w.writerow(
                [semcat(o)]
                + [str(o[x]).replace("\t", " ").replace("\n", " ")[:300] for x in fl[1:]]
            )
    summary[cfg]["top_kinds"] = rows[:40]
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
# print
hdr = "%-18s" % "category" + "".join("%22s" % c for c in CFGS)
print(hdr)
for c in CATS + ["idle_in_main", "idle_other", "host_gap", "TOTAL cycle"]:
    line = "%-18s" % c
    for cfg in CFGS:
        s = summary[cfg]
        cy = s["cycle_ms"] * 1e3
        v = {
            "idle_in_main": s["idle_in_main_us"],
            "idle_other": s["idle_in_other_programs_us"],
            "host_gap": s["host_gap_us"],
            "TOTAL cycle": cy,
        }.get(c, s["cats_us"].get(c, 0))
        line += "{:10.0f}us {:5.1f}% n{:3.0f}".format(v, 100 * v / cy, s["cats_n"].get(c, 0))
    print(line)
