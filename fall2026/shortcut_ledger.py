"""Shortcut ledger (Track A, 2026-10-19): one table per region from shortcut_<region>.txt (shortcut_run.sh).

For every variant: the completeness of the first class per seed, the mean, the change against the unchanged input
(orig, same pipeline), the seed spread of that change, and the pre registered verdict
    |delta| >= max(3 pp, 2 x seed sd of the delta)       -> "depends" (the model's output depends on that input)
    otherwise                                             -> "no"   (within noise at this seed count)
Three blocks:
  1. channel groups: the 15 mean replacement coalitions and the Shapley value of each group (h, s, a, r) over the
     16 coalitions (orig = all groups present, mean_hsar = none). The Shapley value is the average loss of
     completeness attributable to that group; the four values sum to orig minus mean_hsar.
  2. aspect rotation 90 and 180 degrees: a model that reads the absolute facing direction loses completeness; a
     model that only reads slope breaks does not.
  3. hillshade azimuth 0 to 315: the drop at each lighting direction. hs_az315 against orig is the recomputation
     error (should be about 0). A large drop at any azimuth means the model reads the 315 degree shading, not
     the terrain under it; the slope and roughness channels alone did not carry it.
Usage: python shortcut_ledger.py gc exp_b3two_s42 exp_b3two_s43 exp_b3two_s44 [> shortcut_ledger_gc.txt]
"""
import itertools
import math
import re
import sys
from pathlib import Path

region, exps = sys.argv[1], sys.argv[2:]
src = Path(f"shortcut_{region}.txt")
assert src.exists(), f"{src} missing (run shortcut_run.sh {region} ...)"
val, corr = {}, {}
for l in open(src):
    m = re.match(r"\[\S+ area [\d.]+%\] (\S+)\s+shortcut_\w+/(\S+)_prob\.tif .*?within \d+ m: .+? ([\d.]+)%", l)
    if not m:
        continue
    exp, var, v = m.group(1), m.group(2), float(m.group(3))
    val[(exp, var)] = v                                              # last entry wins
    c = re.search(r"corr10 ([\d.]+)% qual10 ([\d.]+)%", l)
    if c:
        corr[(exp, var)] = (float(c.group(1)), float(c.group(2)))
variants = sorted({v for (_, v) in val}, key=lambda s: (s.split("_")[0], len(s), s))
exps = [e for e in exps if any((e, v) in val for v in variants)]
assert exps, "no scored experiment found in " + str(src)
n = len(exps)


def row(var):
    vs = [val.get((e, var)) for e in exps]
    ok = [v for v in vs if v is not None]
    return vs, (sum(ok) / len(ok) if ok else None)


ref_vs, ref = row("orig")
assert ref is not None, "no 'orig' rows: shortcut_run.sh must include the orig variant"
ref_sd = (sum((v - ref) ** 2 for v in ref_vs if v is not None) / max(len([v for v in ref_vs if v is not None]) - 1, 1)) ** 0.5
print(f"shortcut ledger {region} | {n} experiment(s): {', '.join(exps)} | first class completeness at 2% area, 10 m")
print(f"orig: " + " ".join(f"{v:5.1f}" if v is not None else "  n/a" for v in ref_vs) + f" | mean {ref:.1f} | seed sd {ref_sd:.1f}"
      + (f" | corr10 {corr[(exps[0], 'orig')][0]:.1f}% qual10 {corr[(exps[0], 'orig')][1]:.1f}% (first experiment)" if (exps[0], "orig") in corr else ""))
print(f"rule: |delta| >= max(3 pp, 2 x seed sd of delta) -> depends; seeds {n}" + (" (one seed: only the 3 pp rule)" if n < 2 else ""))
hdr = f"{'variant':16s} " + " ".join(f"{'s' + e.split('_s')[-1] if '_s' in e else e[-4:]:>6s}" for e in exps) + f" {'mean':>6s} {'delta':>6s} {'sd':>5s}  verdict"


def block(title, names):
    print(f"\n{title}\n{hdr}")
    out = {}
    for var in names:
        if var not in variants:
            continue
        vs, mean = row(var)
        d = [v - r for v, r in zip(vs, ref_vs) if v is not None and r is not None]
        if not d:
            continue
        delta = sum(d) / len(d)
        sd = (sum((x - delta) ** 2 for x in d) / (len(d) - 1)) ** 0.5 if len(d) > 1 else float("nan")
        thr = max(3.0, 2 * sd) if len(d) > 1 else 3.0
        verdict = "depends" if abs(delta) >= thr else "no"
        out[var] = mean
        print(f"{var:16s} " + " ".join(f"{v:6.1f}" if v is not None else "   n/a" for v in vs)
              + f" {mean:6.1f} {delta:+6.1f} {sd:5.1f}  {verdict}")
    return out


coal = ["mean_" + "".join(c) for k in range(1, 5) for c in itertools.combinations("hsar", k)]
means = block("1. channel groups replaced by their mean (h hillshade, s slope, a aspect pair, r roughness)", coal)
means["orig"] = ref
if all(c in means for c in coal):
    groups = "hsar"
    def v(keep):                      # value of a coalition = completeness with exactly these groups kept
        removed = "".join(g for g in groups if g not in keep)
        return means["orig"] if not removed else means["mean_" + removed]
    print("\nShapley value per group (pp of completeness attributable to the group; sum = orig minus mean_hsar)")
    tot = 0.0
    for g in groups:
        phi = 0.0
        others = [o for o in groups if o != g]
        for k in range(len(others) + 1):
            for S in itertools.combinations(others, k):
                w = math.factorial(len(S)) * math.factorial(len(groups) - len(S) - 1) / math.factorial(len(groups))
                phi += w * (v(set(S) | {g}) - v(set(S)))
        tot += phi
        print(f"  {g}: {phi:+6.1f}")
    print(f"  sum {tot:+6.1f} (orig {means['orig']:.1f} minus mean_hsar {means['mean_hsar']:.1f} = {means['orig'] - means['mean_hsar']:+.1f})")
block("2. aspect vector rotated (sin, cos recomputed; slope and hillshade unchanged; _noh = hillshade replaced by its mean, compare with mean_h)",
      ["aspect_rot090", "aspect_rot180", "aspect_rot090_noh", "aspect_rot180_noh"])
block("3. hillshade recomputed at another azimuth (hs_az315 = recomputation check)", [f"hs_az{a:03d}" for a in range(0, 360, 45)])
