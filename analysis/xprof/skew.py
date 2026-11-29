import json

for c in ["c1", "c64"]:
    a = json.load(open(f"out/i8_{c}.json"))
    b = json.load(open(f"out/i8_{c}_r1.json"))
    A = {o["op"]: o for o in a["ops"] if o["program"] == a["main"]}
    B = {o["op"]: o for o in b["ops"] if o["program"] == b["main"]}

    def tot(D, pred):
        return sum(o["self_us_per_step"] for o in D.values() if pred(o))

    isar = lambda o: o["cat"] == "all-reduce"
    isg = lambda o: o["op"].startswith("gmm_v2")
    print(
        c,
        f"rank0 gmm {tot(A, isg):.0f} ar {tot(A, isar):.0f} | rank1 gmm {tot(B, isg):.0f} ar {tot(B, isar):.0f}",
    )
    common = [k for k in A if k in B and isar(A[k])]
    mn = sum(min(A[k]["self_us_per_step"], B[k]["self_us_per_step"]) for k in common)
    print("  all-reduce instances", len(common), f"sum min(r0,r1) {mn:.0f} us")
    tup = [k for k in common if k.startswith("all-reduce")]
    sing = [k for k in common if not k.startswith("all-reduce")]
    for nm, ks in (("tuple(moe+dense)", tup), ("single(o_proj)", sing)):
        print(
            "  %s n=%d r0 %.0f r1 %.0f min %.0f  min-avg/inst %.2f"
            % (
                nm,
                len(ks),
                sum(A[k]["self_us_per_step"] for k in ks),
                sum(B[k]["self_us_per_step"] for k in ks),
                sum(min(A[k]["self_us_per_step"], B[k]["self_us_per_step"]) for k in ks),
                sum(min(A[k]["avg_us"], B[k]["avg_us"]) for k in ks) / len(ks),
            )
        )
    # gmm per layer diff
    gk = sorted([k for k in A if isg(A[k]) and k in B])
    d = [A[k]["avg_us"] - B[k]["avg_us"] for k in gk]
    print(
        f"  gmm per-instance r0-r1: mean {sum(d) / len(d):.2f}, mean|.| {sum(map(abs, d)) / len(d):.2f} us"
    )
