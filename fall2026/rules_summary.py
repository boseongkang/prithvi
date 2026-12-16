"""Verdict for snap_rules.sh (2026-10-22): reads the b1_extra.sh table and applies the pre-registered rule.
Usage: python rules_summary.py snap_rules_scores.txt "42 43 44 45 46"
"""
import re
import statistics as st
import sys

table, seeds = sys.argv[1], sys.argv[2].split()
row = {}
for l in open(table):
    m = re.match(r"^(exp_\S+)\s+(n/a|[\d.]+%)\s+(n/a|[\d.]+%)\s+(n/a|[\d.]+%)\s+(n/a|[\d.]+%)", l)   # b1_extra table rows only
    if m:
        v = [float(x.rstrip("%")) if x != "n/a" else None for x in m.group(2, 3, 4, 5)]
        row[m.group(1)] = dict(zip(("utahC", "utahB", "ca", "gc"), v))
rules = {"R0 best validation epoch": "exp_b5nohs_s{}", "R1 last epoch (12)": "exp_snp_s{}_ep12",
         "R2 mean of epochs 8, 10, 12": "exp_late_s{}"}
ens = {"R0 best validation epoch": "exp_ens_nohs5", "R1 last epoch (12)": "exp_ens_r1", "R2 mean of epochs 8, 10, 12": "exp_ens_r2"}


def stats(name, key):
    vals = [row.get(name.format(s), {}).get(key) for s in seeds]
    vals = [v for v in vals if v is not None]
    return (st.mean(vals), st.stdev(vals) if len(vals) > 1 else float("nan"), len(vals)) if vals else (None, None, 0)


print(f"{'rule':30s} {'Utah C':>13s} {'CA':>13s} {'Utah B':>8s} {'GC box':>8s}   (single model mean, sd; n seeds)")
res = {}
for r, pat in rules.items():
    out = {k: stats(pat, k) for k in ("utahC", "ca", "utahB", "gc")}
    res[r] = out
    f = lambda t: f"{t[0]:6.1f} ({t[1]:4.1f})" if t[0] is not None else "          n/a"
    g = lambda t: f"{t[0]:8.1f}" if t[0] is not None else "     n/a"
    print(f"{r:30s} {f(out['utahC'])} {f(out['ca'])} {g(out['utahB'])} {g(out['gc'])}   n={out['utahC'][2]}")
print("\n5 seed ensembles (probability mean)")
for r, e in ens.items():
    v = row.get(e, {})
    h = lambda x: f"{x:6.1f}" if x is not None else "   n/a"
    print(f"{r:30s} Utah C {h(v.get('utahC'))}  CA {h(v.get('ca'))}  Utah B {h(v.get('utahB'))}  GC box {h(v.get('gc'))}")
u0, c0 = res["R0 best validation epoch"]["utahC"][0], res["R0 best validation epoch"]["ca"][0]
print(f"\npre-registered verdict against R0 (Utah C {u0}, CA {c0}): ADOPT if CA >= R0 + 3 and Utah C >= R0 - 3; "
      "TRADE-OFF if CA >= R0 + 3 but Utah C lower by more than 3; otherwise NO GAIN")
for r in list(rules)[1:]:
    u, c = res[r]["utahC"][0], res[r]["ca"][0]
    if None in (u, c, u0, c0):
        print(f"  {r}: incomplete"); continue
    v = "ADOPT" if c >= c0 + 3 and u >= u0 - 3 else ("TRADE-OFF" if c >= c0 + 3 else "NO GAIN")
    print(f"  {r}: Utah C {u - u0:+.1f}, CA {c - c0:+.1f} -> {v}")
