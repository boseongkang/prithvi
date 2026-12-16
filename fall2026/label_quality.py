"""Label quality check for mapped fault lines against a DTM (stacked profiles).

Usage:
    python label_quality.py DTM.tif lines.gpkg out_prefix
    FIELD=LINE_TYPE VALUE="Accurately Located" python label_quality.py DTM.tif cgs_ap_traces.gpkg out_prefix   (CGS lines)

For each Well Constrained line:
  1. Stations every STEP m. At each station a profile of +/- HALF m is sampled
     perpendicular to the line. +s always points to the higher (upslope) side of that line.
  2. Slope anomaly per profile = smoothed gradient minus its own median
     (removes the regional hillslope trend).
  3. A line template = median anomaly of all its profiles. Features that run
     along the line (a scarp) add up; features that cross it (channels) average out.
  4. Each profile is cross correlated with the template within +/- MAXSHIFT m.
     shift = how far the terrain feature sits from its typical position at that station.
Outputs per line:
  offset_m   : template peak position. Where the strongest feature sits relative
               to the mapped line (+ = upslope side). Toe mapping gives + values.
  scatter_m  : robust spread of shifts (1.4826 * MAD) among coherent stations.
               Station to station positional scatter of the line relative to the feature.
  coherent   : fraction of stations with correlation >= RMIN.
  contrast   : template peak / robust noise of the template.
Control: the same procedure on pseudo lines shifted CONTROL m to each side.
A label line is called "clear" when its contrast exceeds the 95th percentile of controls.
Limits: coherent features that are not scarps (roads, canals, shorelines, range front)
also produce high contrast. Check the plots.
"""
import os
import sys

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely.geometry import box
from scipy.ndimage import map_coordinates, uniform_filter1d
from numpy.lib.stride_tricks import sliding_window_view

STEP = 10.0      # station spacing (m)
HALF = 50.0      # profile half length (m)
DS = 0.5         # sampling interval (m)
SMOOTH = 2.0     # gradient smoothing window (m)
SEARCH = 30.0    # features are searched within +/- SEARCH m of the line
WIN = 8.0        # half width of the alignment window around the feature (m)
MAXSHIFT = 12.0  # max alignment shift (m)
RMIN = 0.5       # correlation threshold for a coherent station
ZMIN = 8.0       # significance (template / standard error) for a feature
CONTROL = 100.0  # control line shift (m)
MIN_ST = 8       # minimum stations per line
ITER = 3

s = np.arange(-HALF, HALF + DS / 2, DS)
k = max(1, int(round(SMOOTH / DS)))
w = int(round(WIN / DS))
mm = int(round(MAXSHIFT / DS))


def load(dtm_path, gpkg_path, field="MappingConstraint", value="Well Constrained"):
    src = rasterio.open(dtm_path)
    z = src.read(1, masked=True).astype("float32").filled(np.nan)
    g = gpd.read_file(gpkg_path)
    e_r, e_g = src.crs.to_epsg() if src.crs else None, g.crs.to_epsg() if g.crs else None
    print(f"DTM EPSG {e_r} | lines EPSG {e_g}")
    if e_r and e_g and e_r != e_g:
        g = g.to_crs(epsg=e_r)
        print(f"lines reprojected to EPSG {e_r}")
    if field:
        g = g[g[field].astype(str) == str(value)]
        print(f"filter {field} == {value}: {len(g)} features")
    g = g.clip(box(*src.bounds)).explode(index_parts=False)
    g = g[g.geom_type == "LineString"]
    return z, ~src.transform, g


def stations(geom):
    L = geom.length
    out = []
    for d in np.arange(STEP / 2, L - STEP / 2 + 1e-9, STEP):
        p = geom.interpolate(d)
        a = geom.interpolate(max(d - 2.0, 0.0))
        b = geom.interpolate(min(d + 2.0, L))
        tx, ty = b.x - a.x, b.y - a.y
        n = np.hypot(tx, ty)
        if n > 0:
            out.append((p.x, p.y, -ty / n, tx / n))
    return out


def sample_profiles(z, inv, sts, shift):
    Z = []
    for px, py, nx, ny in sts:
        xs = px + (s + shift) * nx
        ys = py + (s + shift) * ny
        cols, rows = inv * (xs, ys)
        zp = map_coordinates(z, [rows - 0.5, cols - 0.5], order=1, mode="constant", cval=np.nan)
        if not np.isnan(zp).any():
            Z.append(zp)
    return np.array(Z)


def anomaly(Z):
    g = uniform_filter1d(np.gradient(Z, DS, axis=1), k, axis=1)
    return g - np.median(g, axis=1, keepdims=True)


def detrend(Z):
    A = np.vstack([s, np.ones_like(s)]).T
    coef, *_ = np.linalg.lstsq(A, Z.T, rcond=None)
    return Z - (A @ coef).T


def zn(x, axis=-1):
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + 1e-9)


def zscore(A):
    T = np.median(A, axis=0)
    mad = 1.4826 * np.median(np.abs(A - T), axis=0)
    return T, T / (1.253 * mad / np.sqrt(len(A)) + 1e-9)


def nearest_peak(zs):
    a = np.abs(zs)
    lim = np.abs(s) <= SEARCH
    cand = [i for i in range(1, len(a) - 1)
            if lim[i] and a[i] >= ZMIN and a[i] >= a[i - 1] and a[i] >= a[i + 1]]
    return min(cand, key=lambda i: abs(s[i])) if cand else None


def local_align(A, ip):
    T = np.median(A, axis=0)
    sh = np.zeros(len(A), int)
    r = np.zeros(len(A))
    for _ in range(ITER):
        Tw = zn(T[ip - w: ip + w + 1])
        sub = A[:, ip - w - mm: ip + w + mm + 1]
        C = (zn(sliding_window_view(sub, 2 * w + 1, axis=1)) * Tw).mean(axis=2)
        j = C.argmax(axis=1)
        r = C[np.arange(len(A)), j]
        sh = j - mm
        good = r >= RMIN
        if good.sum() >= 3:
            sh = sh - int(round(np.median(sh[good])))
        aligned = np.array([np.roll(a, -x) for a, x in zip(A, sh)])
        T = np.median(aligned[good] if good.sum() >= 5 else aligned, axis=0)
    return sh, r


def analyse(A):
    T, zs = zscore(A)
    ip = nearest_peak(zs)
    lim = np.abs(s) <= SEARCH
    out = dict(n=len(A), feature=ip is not None, offset_m=np.nan, sign=0,
               z_raw=float(np.abs(zs[lim]).max()), z_aligned=np.nan,
               coherent=np.nan, scatter_m=np.nan)
    if ip is None:
        return out, np.zeros(len(A), int), np.zeros(len(A))
    sh, r = local_align(A, ip)
    good = r >= RMIN
    aligned = np.array([np.roll(a, -x) for a, x in zip(A, sh)])
    Ta, za = zscore(aligned[good] if good.sum() >= 5 else aligned)
    i2 = ip - w + int(np.argmax(np.abs(Ta[ip - w: ip + w + 1])))
    x = sh[good] * DS
    out.update(offset_m=float(s[i2]), sign=int(np.sign(Ta[i2])), z_aligned=float(abs(za[i2])),
               coherent=float(good.mean()),
               scatter_m=float(1.4826 * np.median(np.abs(x - np.median(x)))) if good.sum() >= 3 else np.nan)
    return out, sh, r


def plot(stacks, path, nmax=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ALIGNED, RAW = "#2a78d6", "#eb6834"
    SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
    items = [(fid, v) for fid, v in stacks.items() if v["feature"] and v["aligned"] is not None]
    items = sorted(items, key=lambda kv: -kv[1]["n"])[:nmax]
    if not items:
        print("no line with a detected feature to plot")
        return
    ncol = 4
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False, facecolor=SURF)
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    for ax, (fid, v) in zip(axes.flat, items):
        ax.set_facecolor(SURF)
        ax.axvline(0, color=INK2, lw=1, ls=":")
        ax.plot(s, v["raw"], color=RAW, lw=2, ls="--", label="stack at mapped line (no alignment)")
        ax.plot(s, v["aligned"], color=ALIGNED, lw=2, label="stack after alignment")
        yi = np.interp(v["offset_m"], s, v["aligned"])
        ax.plot([v["offset_m"]], [yi], "o", ms=7, color=ALIGNED, mec=SURF, mew=2)
        ax.set_title(f"id {fid}  n={v['n']}  offset {v['offset_m']:+.1f} m  scatter {v['scatter_m']:.1f} m",
                     fontsize=9, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    for ax in axes[-1]:
        ax.set_xlabel("distance from mapped line (m), + = upslope side", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("detrended elevation (m)", fontsize=8, color=INK2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.5, 0.005, "dotted line = mapped fault line, dot = detected feature", ha="center",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor=SURF)
    print("saved", path)


def main(dtm_path, gpkg_path, prefix):
    z, inv, g = load(dtm_path, gpkg_path, field=os.environ.get("FIELD", "MappingConstraint"),
                     value=os.environ.get("VALUE", "Well Constrained"))
    if len(g) == 0:
        print("no lines inside this DTM"); return None, None
    idcol = "OBJECTID" if "OBJECTID" in g.columns else None
    rows, stacks = [], {}
    for _, f in g.iterrows():
        sts = stations(f.geometry)
        Z = sample_profiles(z, inv, sts, 0.0)
        if len(Z) < MIN_ST:
            continue
        flip = np.mean(Z[:, s > 0]) < np.mean(Z[:, s < 0])
        if flip:
            Z = Z[:, ::-1]
        res, sh, r = analyse(anomaly(Z))
        fid = f[idcol] if idcol else len(rows)
        rows.append(dict(id=fid, kind="label", length_m=round(f.geometry.length, 1), **res))
        Zd = detrend(Z)
        good = r >= RMIN
        aligned = np.array([np.roll(a, -x) for a, x in zip(Zd, sh)])
        stacks[fid] = dict(raw=np.median(Zd, axis=0),
                           aligned=np.median(aligned[good], axis=0) if good.sum() >= 3 else None, **res)
        for side in (1, -1):
            Zc = sample_profiles(z, inv, sts, side * CONTROL)
            if len(Zc) < MIN_ST:
                continue
            if flip:
                Zc = Zc[:, ::-1]
            resc, _, _ = analyse(anomaly(Zc))
            rows.append(dict(id=fid, kind="control", length_m=round(f.geometry.length, 1), **resc))

    df = pd.DataFrame(rows)
    df.to_csv(prefix + "_lines.csv", index=False)
    lab, con = df[df.kind == "label"], df[df.kind == "control"]

    def q(x):
        x = x.dropna()
        return f"median {x.median():6.1f}  p25 {x.quantile(.25):6.1f}  p75 {x.quantile(.75):6.1f}  (n={len(x)})"

    print(f"lines analysed: {len(lab)}  control pseudo lines: {len(con)}")
    print(f"feature found within +/-{SEARCH:.0f} m (z>={ZMIN:.0f}): label {100 * lab.feature.mean():5.1f}%  "
          f"control {100 * con.feature.mean():5.1f}%")
    print(f"  by length: label {100 * lab.length_m[lab.feature].sum() / lab.length_m.sum():5.1f}%")
    f = lab[lab.feature]
    fc = con[con.feature]
    print(f"|offset_m|  label  : {q(f.offset_m.abs())}")
    print(f"|offset_m|  control: {q(fc.offset_m.abs())}")
    print(f"offset_m (+ = upslope side of line) label: {q(f.offset_m)}")
    print(f"scatter_m   label  : {q(f.scatter_m)}")
    print(f"scatter_m   control: {q(fc.scatter_m)}")
    print(f"coherent    label  : {q(f.coherent)}")
    print(f"coherent    control: {q(fc.coherent)}")
    print(f"peak sign (label): steeper than surroundings {int((f.sign > 0).sum())}, "
          f"gentler or reverse {int((f.sign < 0).sum())}")
    plot(stacks, prefix + "_profiles.png")
    return df, stacks


if __name__ == "__main__":
    main(*sys.argv[1:4])
