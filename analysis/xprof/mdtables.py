import csv
import json

S = json.load(open("summary.json"))
CF = ["fp8_c1", "i8_c1", "bf16_c1", "fp8_c64", "i8_c64"]
NM = {
    "fp8_c1": "FP8 c=1",
    "i8_c1": "INT8 c=1",
    "bf16_c1": "BF16 c=1",
    "fp8_c64": "FP8 c=64",
    "i8_c64": "INT8 c=64",
}
CATS = [
    ("moe_gmm", "MoE expert GEMMs (gmm_v2 x2)"),
    ("moe_glue", "MoE routing/permute/combine glue (incl. router dot, topk)"),
    ("dense_linear", "Dense linears (qkv, o, dense MLP)"),
    ("dense_actquant", "Activation-quant fusions (abs-max, clamp/convert)"),
    ("attn_kernel", "Attention kernel (RPA v3)"),
    ("attn_glue", "Attention glue (KV write/quant, RoPE, reshapes)"),
    ("collectives", "Collectives in forward (all-reduce)"),
    ("lm_head_logits", "lm_head + logits all-gather + softcap"),
    ("sampling", "Sampling (top-k/top-p over 262k vocab)"),
    ("other_elementwise", "Other elementwise (norms, residual)"),
    ("other_copies", "Copies / copy-done waits"),
    ("idle_in_main", "Device idle inside forward program"),
    ("host_gap", "Host gaps between programs"),
]
rows = []
out = ["| Category | " + " | ".join(NM[c] for c in CF) + " |", "|---|" + "---:|" * len(CF)]
for k, lab in CATS:
    cells = []
    for c in CF:
        s = S[c]
        cy = s["cycle_ms"] * 1e3
        v = {
            "idle_in_main": s["idle_in_main_us"] + s["idle_in_other_programs_us"],
            "host_gap": s["host_gap_us"],
        }.get(k, s["cats_us"].get(k, 0))
        cells.append(f"{v / 1e3:.2f} ms ({100 * v / cy:.1f}%)")
        rows.append(
            {
                "cfg": c,
                "category": k,
                "ms_per_step": round(v / 1e3, 4),
                "pct": round(100 * v / cy, 2),
                "ops_per_step": round(s["cats_n"].get(k, 0), 1),
            }
        )
    out.append("| " + lab + " | " + " | ".join(cells) + " |")
out.append(
    "| **Decode cycle (device+host)** | "
    + " | ".join("**{:.2f} ms**".format(S[c]["cycle_ms"]) for c in CF)
    + " |"
)
out.append(
    "| of which forward program | "
    + " | ".join("{:.2f} ms".format(S[c]["main_ms"]) for c in CF)
    + " |"
)
out.append(
    "| implied decode tok/s | "
    + " | ".join("%.0f" % ((1 if "c1" in c else 64) / S[c]["cycle_ms"] * 1e3) for c in CF)
    + " |"
)
open("md_categories.md", "w").write("\n".join(out) + "\n")
with open("categories.tsv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(rows)
# top 25
md = []
for c in CF:
    rs = list(csv.DictReader(open(f"kinds_{c}.tsv"), delimiter="\t"))[:25]
    md.append(f"\n#### {NM[c]} (cycle {S[c]['cycle_ms']:.2f} ms)\n")
    md.append(
        "| # | Kind (category) | Signature (out <- operands) | n/step | avg us | us/step | % cycle | est TFLOP/s | est GB/s |"
    )
    md.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rs, 1):
        sig = r["signature"].replace("|", "/")[:95]
        md.append(
            f"| {i} | `{r['kind'][:48]}` ({r['category']}) | `{sig}` | {float(r['n_per_step']):.0f} | {float(r['avg_us']):.1f} | {float(r['us_per_step']):.0f} | {float(r['pct_cycle']):.1f} | {float(r['est_tflops']):.1f} | {float(r['est_gbps']):.0f} |"
        )
open("md_top25.md", "w").write("\n".join(md) + "\n")
print(open("md_categories.md").read())
