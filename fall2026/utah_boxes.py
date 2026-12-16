"""Rank candidate Utah boxes for new DTM downloads, by labelled fault length.

Slides a box of the same size as B and C (5 km x 10 km, UTM 12N) over the RI-280
lines and reports the boxes with the most Well Constrained length, skipping boxes
that overlap B, C or an already chosen box. Prints UTM and lat/lon bounds for the
OpenTopography request (same dataset as B and C: UGS Wasatch Front 0.5 m,
OTSDEM.122014.26912.1). Coverage of that dataset is NOT checked here; check each
box on the OpenTopography map before requesting.

Usage (server, <work dir>/utah, fault_env):
    python utah_boxes.py [n_boxes]
"""
import sys

import geopandas as gpd
from pyproj import Transformer
from shapely.geometry import box

GPKG = "utah_ri280_10k.gpkg"
W, H, STEP = 5000, 10000, 1000
B = box(435000, 4470000, 440000, 4480000)
C = box(420000, 4540000, 425000, 4550000)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8

g = gpd.read_file(GPKG).to_crs(epsg=26912)
well = g[g.MappingConstraint == "Well Constrained"]
mod = g[g.MappingConstraint != "Well Constrained"]
x0, y0, x1, y1 = well.total_bounds
cands = []
sidx = well.sindex
for x in range(int(x0 // STEP * STEP) - W, int(x1) + STEP, STEP):
    for y in range(int(y0 // STEP * STEP) - H, int(y1) + STEP, STEP):
        b = box(x, y, x + W, y + H)
        hits = well.iloc[list(sidx.intersection(b.bounds))]
        if hits.empty:
            continue
        L = hits.geometry.intersection(b).length.sum()
        if L > 0:
            cands.append((L, b))
cands.sort(key=lambda t: -t[0])

to_ll = Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)
chosen = []
for L, b in cands:
    if b.intersects(B) or b.intersects(C) or any(b.intersects(c) for _, c in chosen):
        continue
    chosen.append((L, b))
    if len(chosen) >= N:
        break

print(f"reference: B Well {well.geometry.intersection(B).length.sum()/1000:.1f} km, "
      f"C Well {well.geometry.intersection(C).length.sum()/1000:.1f} km")
print(f"{'rank':>4} {'Well km':>8} {'other km':>9}  UTM 12N (xmin ymin xmax ymax)        lon/lat (W S E N)")
for i, (L, b) in enumerate(chosen, 1):
    o = mod.geometry.intersection(b).length.sum()
    xs, ys, xe, ye = b.bounds
    (w, s), (e, n) = to_ll.transform(xs, ys), to_ll.transform(xe, ye)
    print(f"{i:4d} {L/1000:8.1f} {o/1000:9.1f}  {xs:.0f} {ys:.0f} {xe:.0f} {ye:.0f}   {w:.4f} {s:.4f} {e:.4f} {n:.4f}")
