"""Distance from each mapped line to the nearest concave slope break (toe).

Usage (same folder as label_quality.py):
    python toe_offset.py DTM.tif lines.gpkg out_prefix [field value]
    field value default: MappingConstraint "Well Constrained"
    e.g. lines with a certainty column: python toe_offset.py garlock.tif lines.shp out certainty certain

At every station a profile of +/- R m is fitted with a hinge model
    z = a + b*s + c*max(0, s - t)
for every candidate t in [-TMAX, TMAX]. The best t is the slope break.
c > 0 means the upslope side is steeper (concave break, toe of a steeper slope).
gain = 1 - SSE_hinge / SSE_line tells how much better a break explains the profile.
A station counts when c >= CMIN and gain >= GMIN.
Same fit on control profiles shifted CONTROL m to each side.
If lines sit on toes, label |t| concentrates near 0; control |t| spreads (median near TMAX/2).
"""
import sys

import numpy as np
import pandas as pd

from label_quality import load, stations, sample_profiles, s, DS

R = 30.0        # fit window half length (m)
TMAX = 25.0     # break search range (m)
GMIN = 0.5      # minimum fit gain for a clear break
CMIN = 0.05     # minimum slope change at the break (0.05 = about 3 degrees)
CONTROL = 100.0
MIN_ST = 8

sel = np.abs(s) <= R
sw = s[sel]
ts = sw[np.abs(sw) <= TMAX]


def hinge(Z):
    Y = Z[:, sel].T                                   # (ns, n)
    X0 = np.vstack([np.ones_like(sw), sw]).T
    c0, *_ = np.linalg.lstsq(X0, Y, rcond=None)
    sse0 = ((Y - X0 @ c0) ** 2).sum(axis=0)
    best = np.full(Y.shape[1], np.inf)
    bt = np.zeros(Y.shape[1])
    bc = np.zeros(Y.shape[1])
    for t in ts:
        X = np.vstack([np.ones_like(sw), sw, np.maximum(0, sw - t)]).T
        c, *_ = np.linalg.lstsq(X, Y, rcond=None)
        sse = ((Y - X @ c) ** 2).sum(axis=0)
        upd = sse < best
        best[upd], bt[upd], bc[upd] = sse[upd], t, c[2][upd]
    gain = 1 - best / (sse0 + 1e-9)
    return bt, bc, gain


def main(dtm_path, gpkg_path, prefix, field="MappingConstraint", value="Well Constrained"):
    z, inv, g = load(dtm_path, gpkg_path, field, value)
    if len(g) == 0:
        print("no lines inside this DTM"); return
    idcol = "OBJECTID" if "OBJECTID" in g.columns else None
    rows = []
    for n_line, (_, f) in enumerate(g.iterrows()):
        sts = stations(f.geometry)
        Z = sample_profiles(z, inv, sts, 0.0)
        if len(Z) < MIN_ST:
            continue
        flip = np.mean(Z[:, s > 0]) < np.mean(Z[:, s < 0])
        fid = f[idcol] if idcol else n_line
        for kind, shift in (("label", 0.0), ("control", CONTROL), ("control", -CONTROL)):
            Zk = Z if shift == 0 else sample_profiles(z, inv, sts, shift)
            if len(Zk) < MIN_ST:
                continue
            if flip:
                Zk = Zk[:, ::-1]
            t, c, gain = hinge(Zk)
            for ti, ci, gi in zip(t, c, gain):
                rows.append(dict(id=fid, kind=kind, t=ti, c=ci, gain=gi))

    df = pd.DataFrame(rows)
    if df.empty:
        print("no line long enough for the analysis"); return
    df.to_csv(prefix + "_toe_stations.csv", index=False)
    df["ok"] = (df.c >= CMIN) & (df.gain >= GMIN)

    def pct(a, v):
        return 100 * (a <= v).mean()

    print(f"stations: label {int((df.kind == 'label').sum())}  control {int((df.kind == 'control').sum())}")
    for kind in ("label", "control"):
        d = df[df.kind == kind]
        ok = d[d.ok]
        a = ok.t.abs()
        print(f"{kind:7s} clear concave break: {100 * d.ok.mean():5.1f}% of stations | "
              f"|t| median {a.median():5.1f}  <=2.5m {pct(a, 2.5):5.1f}%  <=5m {pct(a, 5):5.1f}%  "
              f"<=10m {pct(a, 10):5.1f}%  | signed t median {ok.t.median():+5.1f}")
    print(f"uniform reference for |t| over +/-{TMAX:.0f} m: median {TMAX / 2:.1f}, "
          f"<=2.5m {100 * 2.5 / TMAX:.0f}%, <=5m {100 * 5 / TMAX:.0f}%, <=10m {100 * 10 / TMAX:.0f}%")

    lab = df[(df.kind == "label") & df.ok]
    per = lab.groupby("id").t.agg(n="size", med="median",
                                  mad=lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))
    per = per[per.n >= 5]
    per.to_csv(prefix + "_toe_lines.csv")
    print(f"lines with >=5 clear stations: {len(per)}")
    print(f"  per line median t: median {per.med.median():+5.1f}  p25 {per.med.quantile(.25):+5.1f}  "
          f"p75 {per.med.quantile(.75):+5.1f}")
    print(f"  per line scatter (1.4826*MAD): median {per['mad'].median():5.1f}  "
          f"p25 {per['mad'].quantile(.25):5.1f}  p75 {per['mad'].quantile(.75):5.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
