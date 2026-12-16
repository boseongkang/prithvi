"""Automatic audit of false positives on Utah C (no manual labelling).

Every false positive blob (predicted fault pixels farther than FAR_M from any Well
Constrained line) is tagged with objective, map based causes:
  edge        within EDGE_M of DTM NoData (tile or acquisition edge)
  well_near   within NEAR_M of a Well Constrained line (labelled fault, position offset)
  other_near  within NEAR_M of a Moderately or Inferred line (fault exists, weaker label)
  road        within ROAD_M of an OpenStreetMap road, railway, canal or ditch
  channel     within CHAN_M of a drainage line (flow accumulation from the DTM, pysheds)
  steep       median slope of the blob above STEEP_DEG
  unexplained none of the above
Each blob gets the first tag in that order (primary) and all tags that apply (any).
Shares are reported by pixel area. The largest unexplained blobs are written as image
cards (hillshade, prediction, labels) with a Google Maps link for a satellite look,
so an expert only has to look at what the maps cannot explain.

Usage (server, <work dir>/utah, fault_env):
    python fp_audit.py <prob.tif> <threshold> <out_dir>
    e.g. python fp_audit.py exp_mix512_s42/utahC_prob.tif 0.55 audit_mix512_s42
Needs: pilot_c/output_be.tif, utah_ri280_10k.gpkg (same as eval_utah.py).
Optional: pip install pysheds   (without it the channel tag is skipped)
Network: one Overpass API request for OSM ways (skipped with a message if it fails).
"""
import json
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage as ndi
from shapely.geometry import LineString, box

DTM = "pilot_c/output_be.tif"
GPKG = "utah_ri280_10k.gpkg"
PX = 0.5
BUFFER_M = 2.5          # Well GT width, as eval_utah.py
IGNORE_M = 10.0         # ignore band around Moderately / Inferred, as eval_utah.py
FAR_M = 10.0            # a prediction this far from Well GT is a false positive at every reported tolerance
NEAR_M = 50.0
EDGE_M = 10.0
ROAD_M = 15.0
CHAN_M = 10.0
CHAN_AREA_M2 = 2500.0   # contributing area that starts a drainage line
STEEP_DEG = 35.0
MIN_BLOB_PX = 20        # ignore specks below 5 m2
N_CARDS = 30
CARD_M = 150.0          # card half width

prob_path, thr, out = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

with rasterio.open(prob_path) as r:
    prob = r.read(1).astype(np.float32)
    tr, shape, crs = r.transform, (r.height, r.width), r.crs
with rasterio.open(DTM) as r:
    assert (r.height, r.width) == shape and r.transform.almost_equals(tr), "grid mismatch"
    zm = r.read(1, masked=True)
valid = ~np.ma.getmaskarray(zm) & np.isfinite(zm.filled(np.nan))
z = zm.filled(np.nan).astype(np.float32)
print(f"grid {shape[1]}x{shape[0]} ({shape[0]*shape[1]*PX*PX/1e6:.2f} km2), valid {100*valid.mean():.1f}%", flush=True)

g = gpd.read_file(GPKG)
if crs.to_epsg() and g.crs.to_epsg() and crs.to_epsg() != g.crs.to_epsg():
    g = g.to_crs(crs)
bounds = box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f)
g = g[g.intersects(bounds)]
well = g[g.MappingConstraint == "Well Constrained"]
other = g[g.MappingConstraint != "Well Constrained"]


def burn(geoms):
    geoms = [x for x in geoms if x is not None and not x.is_empty]
    if not geoms:
        return np.zeros(shape, bool)
    return rasterize(((x, 1) for x in geoms), out_shape=shape, transform=tr, dtype="uint8").astype(bool)


def dist_m(mask):
    """Distance in metres to the nearest True pixel (inf if none)."""
    if not mask.any():
        return np.full(shape, np.inf, np.float32)
    return (ndi.distance_transform_edt(~mask) * PX).astype(np.float32)


well_line, other_line = burn(well.geometry), burn(other.geometry)
gt = burn(well.geometry.buffer(BUFFER_M)) & valid
ignore = burn(other.geometry.buffer(IGNORE_M)) & ~gt
d_well, d_other = dist_m(well_line), dist_m(other_line)
d_edge = dist_m(~valid)

pred = (prob > thr) & valid & ~ignore
tp_area = int((pred & (d_well <= FAR_M)).sum())
fp = pred & (d_well > FAR_M)
print(f"threshold {thr}: predicted {int(pred.sum())} px, within {FAR_M:.0f} m of Well {tp_area}, "
      f"false positive {int(fp.sum())} px", flush=True)

# ---------------- OpenStreetMap roads, railways, canals ----------------
d_road, road_ok = np.full(shape, np.inf, np.float32), False
try:
    import requests
    from pyproj import Transformer
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    xs = [bounds.bounds[0], bounds.bounds[2]]; ys = [bounds.bounds[1], bounds.bounds[3]]
    lon, lat = t.transform([xs[0], xs[1], xs[0], xs[1]], [ys[0], ys[0], ys[1], ys[1]])
    s, w, n, e = min(lat), min(lon), max(lat), max(lon)
    q = (f'[out:json][timeout:120];(way["highway"]({s},{w},{n},{e});way["railway"]({s},{w},{n},{e});'
         f'way["waterway"~"canal|ditch|drain"]({s},{w},{n},{e}););out geom;')
    resp = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=180,
                         headers={"User-Agent": "prithvi-fp-audit/1.0 (academic research script)",
                                  "Accept": "application/json"})
    resp.raise_for_status()
    lines = [LineString([(p["lon"], p["lat"]) for p in el["geometry"]])
             for el in resp.json()["elements"] if el.get("geometry") and len(el["geometry"]) > 1]
    osm = gpd.GeoDataFrame(geometry=lines, crs="EPSG:4326").to_crs(crs)
    osm.to_file(out / "osm_ways.gpkg", driver="GPKG")
    d_road, road_ok = dist_m(burn(osm.geometry)), True
    print(f"OSM: {len(osm)} ways", flush=True)
except Exception as ex:
    print(f"OSM skipped ({type(ex).__name__}: {ex})", flush=True)

# ---------------- drainage lines from the DTM ----------------
d_chan, chan_ok = np.full(shape, np.inf, np.float32), False
chan_cache = Path(f"{DTM}.chan{int(CHAN_AREA_M2)}.npy")   # drainage lines take minutes; computed once per DTM
try:
    if chan_cache.exists():
        d_chan, chan_ok = dist_m(np.load(chan_cache)), True
        print(f"drainage lines loaded from {chan_cache}", flush=True)
        raise StopIteration
    if not hasattr(np, "in1d"):          # pysheds still calls np.in1d, removed in recent numpy
        np.in1d = np.isin
    from pysheds.grid import Grid
    grid = Grid.from_raster(DTM)
    dem = grid.read_raster(DTM)
    dem = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
    fdir = grid.flowdir(dem)
    acc = np.asarray(grid.accumulation(fdir))
    assert acc.shape == shape
    chan = (acc * PX * PX >= CHAN_AREA_M2) & valid
    np.save(chan_cache, chan)
    d_chan, chan_ok = dist_m(chan), True
    print(f"drainage lines computed, cached in {chan_cache}", flush=True)
except StopIteration:
    pass
except Exception as ex:
    print(f"channel tag skipped ({type(ex).__name__}: {ex}); pip install pysheds to enable", flush=True)

# ---------------- slope ----------------
zf = np.where(valid, z, np.nanmedian(z[valid]))
gy, gx = np.gradient(zf, PX)
slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
del gx, gy, zf

# ---------------- blobs and tags ----------------
lab, n = ndi.label(fp, structure=np.ones((3, 3)))
idx = np.arange(1, n + 1)
area = ndi.sum(np.ones(shape, np.float32), lab, idx)
keep = area >= MIN_BLOB_PX
idx, area = idx[keep], area[keep]
mn = lambda d: ndi.minimum(d, lab, idx) if len(idx) else np.array([])
feats = {
    "edge": mn(d_edge) <= EDGE_M,
    "well_near": mn(d_well) <= NEAR_M,
    "other_near": mn(d_other) <= NEAR_M,
    "road": mn(d_road) <= ROAD_M,
    "channel": mn(d_chan) <= CHAN_M,
    "steep": ndi.median(slope, lab, idx) >= STEEP_DEG if len(idx) else np.array([]),
}
order = list(feats)
primary = np.array(["unexplained"] * len(idx), dtype=object)
for k in reversed(order):
    primary[feats[k]] = k
tot = area.sum()

rows = []
print(f"\nfalse positive blobs >= {MIN_BLOB_PX} px: {len(idx)}, area {tot*PX*PX:.0f} m2")
print(f"{'tag':12s} {'primary share':>14s} {'blobs':>6s} {'any share':>10s}")
for k in order + ["unexplained"]:
    m = primary == k
    anyshare = (area[feats[k]].sum() / tot) if k in feats and tot else (area[m].sum() / tot if tot else 0)
    rows.append({"tag": k, "primary_area_share": float(area[m].sum() / tot) if tot else 0.0,
                 "primary_blobs": int(m.sum()), "any_area_share": float(anyshare)})
    print(f"{k:12s} {100*rows[-1]['primary_area_share']:13.1f}% {rows[-1]['primary_blobs']:6d} {100*anyshare:9.1f}%")
# pixel level check against the base rate: is a cause really enriched among false positives,
# or does it simply cover that much of the map? (ratio > 1 = enriched)
fpk = np.isin(lab, idx)
evalm = valid & ~ignore & (d_well > FAR_M)
conds = {"edge": d_edge <= EDGE_M, "well_near": d_well <= NEAR_M, "other_near": d_other <= NEAR_M,
         "road": d_road <= ROAD_M, "channel": d_chan <= CHAN_M, "steep": slope >= STEEP_DEG}
print(f"\npixel level: share of false positive pixels vs share of the whole map (outside {FAR_M:.0f} m of Well)")
print(f"{'tag':12s} {'FP pixels':>10s} {'map':>8s} {'ratio':>7s}")
base = {}
for k, c in conds.items():
    a, b = float((c & fpk).sum() / max(fpk.sum(), 1)), float((c & evalm).sum() / max(evalm.sum(), 1))
    base[k] = {"fp_px_share": a, "map_share": b, "ratio": a / b if b > 0 else None}
    print(f"{k:12s} {100*a:9.1f}% {100*b:7.1f}% {a/b if b > 0 else float('nan'):7.2f}")
if not road_ok:
    print("note: road tag not available (OSM request failed)")
if not chan_ok:
    print("note: channel tag not available (pysheds missing)")

summary = {"prob": prob_path, "threshold": thr, "far_m": FAR_M, "pred_px": int(pred.sum()),
           "within_far_px": tp_area, "fp_px": int(fp.sum()), "blobs": int(len(idx)),
           "road_tag": road_ok, "channel_tag": chan_ok, "tags": rows, "pixel_vs_map": base}
with open(out / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ---------------- cards for the largest unexplained blobs ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer

to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
objs = ndi.find_objects(lab)
un = np.where(primary == "unexplained")[0]
un = un[np.argsort(-area[un])][:N_CARDS]
h = int(CARD_M / PX)
html = ["<html><head><meta charset='utf-8'><title>FP audit</title></head><body>",
        f"<h2>{prob_path} at {thr}: largest unexplained false positives</h2>",
        "<p>Left: hillshade. Right: this blob (yellow), other predictions (red), Well lines (cyan), Moderately/Inferred lines (green).</p>"]
for rank, j in enumerate(un, 1):
    sl = objs[idx[j] - 1]
    cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
    y0, y1 = max(cy - h, 0), min(cy + h, shape[0]); x0, x1 = max(cx - h, 0), min(cx + h, shape[1])
    zz = z[y0:y1, x0:x1]
    gy, gx = np.gradient(np.nan_to_num(zz, nan=np.nanmedian(zz)), PX)
    az, alt = np.radians(315), np.radians(45)
    hs = np.sin(alt) * np.cos(np.arctan(np.hypot(gx, gy))) + np.cos(alt) * np.sin(np.arctan(np.hypot(gx, gy))) * np.cos(az - np.arctan2(-gx, gy))
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a in ax:
        a.imshow(hs, cmap="gray"); a.set_xticks([]); a.set_yticks([])
    ax[1].imshow(np.ma.masked_where(~pred[y0:y1, x0:x1], np.ones_like(hs)), cmap="autumn", alpha=0.6)
    ax[1].imshow(np.ma.masked_where(~(lab[y0:y1, x0:x1] == idx[j]), np.ones_like(hs)), cmap="autumn_r", alpha=0.9)
    ax[1].contour(well_line[y0:y1, x0:x1], levels=[0.5], colors="cyan", linewidths=1)
    ax[1].contour(other_line[y0:y1, x0:x1], levels=[0.5], colors="lime", linewidths=1)
    X, Y = rasterio.transform.xy(tr, cy, cx)
    lo, la = to_ll.transform(X, Y)
    title = (f"#{rank} area {area[j]*PX*PX:.0f} m2 | slope {float(ndi.median(slope, lab, idx[j])):.0f} deg | "
             f"Well {float(ndi.minimum(d_well, lab, idx[j])):.0f} m")
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    png = f"card_{rank:02d}.png"; fig.savefig(out / png, dpi=90); plt.close(fig)
    url = f"https://www.google.com/maps/@{la:.6f},{lo:.6f},300m/data=!3m1!1e3"
    html.append(f"<h3>{title}</h3><p><a href='{url}'>satellite view {la:.5f}, {lo:.5f}</a></p><img src='{png}' width='900'>")
html.append("</body></html>")
(out / "cards.html").write_text("\n".join(html))
print(f"\nwrote {out}/summary.json, {len(un)} cards, {out}/cards.html")
