"""Mapped fault line vs DTM scarp: perpendicular profile offset check.

Usage:
    python profile_offset.py DTM.tif lines.gpkg out.csv

For every Well Constrained line, a station is placed every STEP m.
At each station a profile of +/- HALF m is sampled perpendicular to the line,
the steepest point of the profile (smoothed gradient) is taken as the scarp,
and its distance from the line is recorded as the offset.
A control profile is taken at the same station shifted CONTROL m to the east side.
If the lines sit on real scarps, label offsets concentrate near 0 while control
offsets spread out (uniform reference: median 12.5 m).
Assumption: inside the window, the scarp is the steepest feature. Channel banks
or hillslopes steeper than the scarp inside the window inflate the offset.
"""
import sys

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely.geometry import box
from scipy.ndimage import map_coordinates, uniform_filter1d

STEP = 20.0     # station spacing along each line (m)
HALF = 25.0     # half length of each perpendicular profile (m)
DS = 0.5        # sampling interval along the profile (m)
SMOOTH = 2.0    # gradient smoothing window (m)
CONTROL = 60.0  # shift of the control profile (m)
CLEAR = 2.0     # peak gradient / median gradient ratio treated as a clear scarp

dtm_path, gpkg_path, out_csv = sys.argv[1:4]

src = rasterio.open(dtm_path)
z = src.read(1, masked=True).astype("float32").filled(np.nan)
inv = ~src.transform
print("DTM CRS:", src.crs, "| pixel:", src.res)

g = gpd.read_file(gpkg_path)
print("Lines CRS:", g.crs)
g = g[g["MappingConstraint"] == "Well Constrained"]
g = g.clip(box(*src.bounds)).explode(index_parts=False)
g = g[g.geom_type == "LineString"]
idcol = "OBJECTID" if "OBJECTID" in g.columns else None

s = np.arange(-HALF, HALF + DS / 2, DS)
k = max(1, int(round(SMOOTH / DS)))


def profile(px, py, nx, ny, shift):
    xs = px + (s + shift) * nx
    ys = py + (s + shift) * ny
    cols, rows = inv * (xs, ys)
    zp = map_coordinates(z, [rows - 0.5, cols - 0.5], order=1,
                         mode="constant", cval=np.nan)
    if np.isnan(zp).any():
        return None
    gr = np.abs(uniform_filter1d(np.gradient(zp, DS), k))
    i = int(np.argmax(gr))
    med = float(np.median(gr))
    return s[i], gr[i], (gr[i] / med) if med > 0 else np.inf, xs[i], ys[i]


rows = []
for _, feat in g.iterrows():
    geom = feat.geometry
    L = geom.length
    if L < STEP:
        continue
    for d in np.arange(STEP / 2, L - STEP / 2 + 1e-9, STEP):
        p = geom.interpolate(d)
        a = geom.interpolate(max(d - 1.0, 0.0))
        b = geom.interpolate(min(d + 1.0, L))
        tx, ty = b.x - a.x, b.y - a.y
        n = np.hypot(tx, ty)
        if n == 0:
            continue
        nx, ny = -ty / n, tx / n
        if nx < 0:  # normal always points east, so a positive offset means scarp east of line
            nx, ny = -nx, -ny
        for kind, shift in (("label", 0.0), ("control", CONTROL)):
            r = profile(p.x, p.y, nx, ny, shift)
            if r is None:
                continue
            rows.append(dict(
                id=feat[idcol] if idcol else None, x=round(p.x, 1), y=round(p.y, 1),
                kind=kind, offset=r[0], sx=round(float(r[3]), 1), sy=round(float(r[4]), 1),
                peak_slope_deg=round(float(np.degrees(np.arctan(r[1]))), 1),
                ratio=round(float(r[2]), 2)))

df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)

print(f"lines used: {len(g)}  stations with data: {(df.kind == 'label').sum()}")
for kind in ("label", "control"):
    for name, sub in (("all", df[df.kind == kind]),
                      ("clear", df[(df.kind == kind) & (df.ratio >= CLEAR)])):
        a = sub.offset.abs()
        if len(a) == 0:
            continue
        print(f"{kind:7s} {name:5s} n={len(a):4d}  median={a.median():5.1f}  "
              f"p75={a.quantile(.75):5.1f}  p90={a.quantile(.9):5.1f}  "
              f"<=2.5m {100 * (a <= 2.5).mean():5.1f}%  <=5m {100 * (a <= 5).mean():5.1f}%  "
              f"<=10m {100 * (a <= 10).mean():5.1f}%  signed median={sub.offset.median():5.1f}")
print("uniform reference (no relation to terrain): median 12.5, <=2.5m 10%, <=5m 20%, <=10m 40%")
