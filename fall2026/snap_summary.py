"""Summary of the snapshot sweep (2026-10-22): one row per snapshot, box flat (0 to 5 deg) prediction share and recall,
box and Utah C overall recall, and the verdict per run under the rule fixed in snap_sweep.sh.
Usage: python snap_summary.py snap_strata_gc.txt snap_strata_utahC.txt exp_b5nohs_s42 ... (runs, for the selected epoch)
"""
import json
import re
import sys
from pathlib import Path

gc_file, ut_file, exps = sys.argv[1], sys.argv[2], sys.argv[3:]


def parse(path):
    """{label: (overall recall, [pred% per bin], [recall per bin])}, last entry wins."""
    out, cur = {}, None
    for l in open(path):
        m = re.match(r"\[\S+ area [\d.]+%\] (\S+) \S+_prob\.tif .*recall ([\d.]+)%", l)
        if m:
            cur = m.group(1); out[cur] = [float(m.group(2)), None, None]; continue
        if cur and l.strip().startswith("pred%"):
            out[cur][1] = [float(v) for v in re.findall(r"([\d.]+)%", l)]
        elif cur and l.strip().startswith("recall"):
            out[cur][2] = [float(v) for v in re.findall(r"([\d.]+)%", l)]
    return out


gc, ut = parse(gc_file), parse(ut_file)
print("snapshot sweep: box = central Garlock (diagnosis only), flat = 0 to 5 deg bin; collapsed = box flat pred% < 6")
print(f"{'snapshot':26s} {'box flat pred%':>14s} {'box flat rec':>12s} {'box all':>8s} {'Utah C all':>10s} {'Utah flat rec':>13s}")
for e in exps:
    run = e.replace("exp_", "")
    try:
        sel = json.load(open(Path(e) / "test_results.json"))["best_epoch"]
    except Exception:
        sel = None
    rows = sorted(k for k in gc if Path(k).name.startswith(run + "_ep"))
    flat, utall = [], []
    for k in rows:
        g, u = gc[k], ut.get(k)
        ep = int(Path(k).name.split("_ep")[-1])
        mark = "  <- selected" if sel is not None and ep == int(sel) else ""
        fp, fr = (g[1][0], g[2][0]) if g[1] and g[2] else (float("nan"), float("nan"))
        ua = u[0] if u else float("nan")
        uf = u[2][0] if u and u[2] else float("nan")
        flat.append(fp); utall.append(ua)
        print(f"{Path(k).name:26s} {fp:14.1f} {fr:12.1f} {g[0]:8.1f} {ua:10.1f} {uf:13.1f}{mark}")
    if not rows:
        print(f"{run:26s} no snapshots scored"); continue
    s_idx = next((i for i, k in enumerate(rows) if sel is not None and int(Path(k).name.split('_ep')[-1]) == int(sel)), None)
    if s_idx is None:
        verdict = "selected epoch not among the snapshots (compare by hand)"
    elif flat[s_idx] >= 6:
        verdict = "not collapsed at the selected epoch"
    elif any(f >= 10 and abs(u - utall[s_idx]) <= 3 for f, u in zip(flat, utall)):
        verdict = "SELECTION: a snapshot with flat pred% >= 10 and Utah C within 3 pp exists"
    elif all(f < 6 for f in flat):
        verdict = "TRAJECTORY: collapsed at every snapshot"
    else:
        verdict = "mixed: recovers only at snapshots with a different Utah C score (read the rows)"
    print(f"  -> {run}: {verdict}\n")
