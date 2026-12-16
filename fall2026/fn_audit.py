"""Missed fault audit on Utah C: what does the model output where it misses a Well fault?

For every pixel of a Well Constrained line:
  detected   prediction (prob > threshold) within NEAR_M
  peak       highest probability within NEAR_M (how close the model came)
  relief     elevation range within RELIEF_M (a proxy for scarp size)
The peak of missed line pixels is compared with the peak around random pixels far
from any fault (the background). If missed faults show peaks well above background,
the model sees them but the threshold or calibration cuts them off. If their peaks
look like background, the model does not respond to that terrain at all.

Outputs: summary table, per line table (lines.csv), cards of the longest missed
segments with the probability map (not just the thresholded mask), cards.html.

Usage (server, <work dir>/utah, fault_env):
    python fn_audit.py exp_mix512_s42
Other region, e.g. Utah B (training region):
    DTM=pilot_b/output_be.tif PROB=utahB_prob.tif TAG=_B python fn_audit.py exp_mix512_s42
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage as ndi
from scipy.ndimage import maximum_filter, minimum_filter
from shapely.geometry import box

import os
DTM = os.environ.get("DTM", "pilot_c/output_be.tif")
GPKG = os.environ.get("GPKG", "utah_ri280_10k.gpkg")
PROB = os.environ.get("PROB", "utahC_prob.tif")      # file name inside the experiment folder
TAG = os.environ.get("TAG", "")                      # suffix for the output folder
CH = os.environ.get("CH", "")                        # channel folder, used when no DTM exists (no relief then)
PX = 0.5
NEAR_M = 10.0
RELIEF_M = 20.0
BG_FAR_M = 200.0
N_CARDS = 20
CARD_M = 150.0

exp = Path(sys.argv[1])
T = float(os.environ["T"]) if os.environ.get("T") else round(json.load(open(exp / "test_results.json"))["best_threshold"], 2)
out = exp / f"fn_audit{TAG}"
out.mkdir(exist_ok=True)

with rasterio.open(exp / PROB) as r:
    prob = r.read(1).astype(np.float32)
    tr, shape, crs = r.transform, (r.height, r.width), r.crs
HAVE_DTM = Path(DTM).exists()
src_valid = DTM if HAVE_DTM else str(Path(CH) / "slope.tif")
assert Path(src_valid).exists(), f"no DTM ({DTM}) and no channel folder (set CH=...)"
with rasterio.open(src_valid) as r:
    zm = r.read(1, masked=True)
    assert (r.height, r.width) == shape, "grid of DTM / channels differs from the probability map"
valid = ~np.ma.getmaskarray(zm) & np.isfinite(zm.filled(np.nan))
z = zm.filled(np.nan).astype(np.float32) if HAVE_DTM else None
if not HAVE_DTM:
    with rasterio.open(Path(CH) / "hillshade.tif") as r:
        hs_full = r.read(1).astype(np.float32)
    print(f"no DTM at {DTM}: validity from {src_valid}, cards from hillshade.tif, relief skipped")

g = gpd.read_file(GPKG)
if crs.to_epsg() and g.crs.to_epsg() and crs.to_epsg() != g.crs.to_epsg():
    g = g.to_crs(crs)
g = g[g.intersects(box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f))].reset_index(drop=True)
FIELD, VALUE = os.environ.get("FIELD", "MappingConstraint"), os.environ.get("VALUE", "Well Constrained")
well = g[g[FIELD].astype(str) == VALUE].reset_index(drop=True)   # CGS: FIELD=LINE_TYPE VALUE="Accurately Located"

# line id raster (1..n) for Well lines, one pixel wide
line_id = rasterize(((geom, i + 1) for i, geom in enumerate(well.geometry)), out_shape=shape,
                    transform=tr, dtype="int32")
line_id[~valid] = 0
on = line_id > 0
r_near = int(NEAR_M / PX)
pred = (prob > T) & valid
detected = maximum_filter(pred.astype(np.uint8), size=2 * r_near + 1) > 0
peak = maximum_filter(np.where(valid, prob, 0), size=2 * r_near + 1)
if HAVE_DTM:
    zf = np.where(valid, z, np.nanmedian(z[valid]))
    r_rel = int(RELIEF_M / PX)
    relief = maximum_filter(zf, size=2 * r_rel + 1) - minimum_filter(zf, size=2 * r_rel + 1)
    del zf
else:
    relief = np.full(shape, np.nan, np.float32)

any_fault = rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=tr, dtype="uint8") > 0
far = ndi.distance_transform_edt(~any_fault) * PX > BG_FAR_M
rng = np.random.default_rng(0)
bg_idx = np.flatnonzero(far & valid)
bg_idx = rng.choice(bg_idx, size=min(200000, len(bg_idx)), replace=False)
bg_peak = peak.ravel()[bg_idx]
bg_relief = relief.ravel()[bg_idx]

hit, miss = on & detected, on & ~detected
pk_miss, pk_hit = peak[miss], peak[hit]
print(f"{exp}: threshold {T} | Well line pixels {int(on.sum())} ({on.sum()*PX/1000:.2f} km)")
print(f"detected within {NEAR_M:.0f} m: {100*hit.sum()/on.sum():.1f}% of line length")

bins = sorted({0, 0.05, 0.1, 0.2, 0.3, T, 1.01})
labels = [f"{a:.2f}-{b:.2f}" if b <= 1 else f">={a:.2f}" for a, b in zip(bins[:-1], bins[1:])]


def hist(v):
    h, _ = np.histogram(v, bins=bins)
    return 100 * h / max(len(v), 1)


print(f"\nhighest probability within {NEAR_M:.0f} m (share of pixels)")
print(f"{'peak':>11s} {'missed fault':>13s} {'detected fault':>15s} {'background':>11s}")
for lab_, a, b, c in zip(labels, hist(pk_miss), hist(pk_hit), hist(bg_peak)):
    print(f"{lab_:>11s} {a:12.1f}% {b:14.1f}% {c:10.1f}%")
print(f"{'median':>11s} {np.median(pk_miss):13.3f} {np.median(pk_hit) if len(pk_hit) else float('nan'):15.3f} {np.median(bg_peak):11.3f}")

if HAVE_DTM:
  print(f"\nelevation range within {RELIEF_M:.0f} m (scarp size proxy), median")
  print(f"  missed fault {np.median(relief[miss]):.1f} m | detected fault {np.median(relief[hit]) if hit.any() else float('nan'):.1f} m | background {np.median(bg_relief):.1f} m")
  for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9)]:
    m = on & (relief >= lo) & (relief < hi)
    if m.sum():
        print(f"  relief {lo:>2.0f}-{hi if hi < 1e8 else 'max':>3} m: {m.sum()*PX/1000:5.2f} km of line, detected {100*(m & detected).sum()/m.sum():5.1f}%")

# per line table
ids = np.arange(1, len(well) + 1)
n_px = ndi.sum(on, line_id, ids)
n_hit = ndi.sum(hit, line_id, ids)
med_peak = ndi.median(peak, line_id, ids)
med_rel = ndi.median(relief, line_id, ids)
with open(out / "lines.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["line", "length_m", "detected_share", "median_peak", "median_relief_m"])
    for i in range(len(ids)):
        if n_px[i] > 0:
            w.writerow([int(ids[i]), round(n_px[i] * PX, 1), round(n_hit[i] / n_px[i], 3),
                        round(float(med_peak[i]), 3), round(float(med_rel[i]), 2)])

# cards: longest missed runs along the lines
seg, ns = ndi.label(maximum_filter(miss.astype(np.uint8), size=5) > 0)
seg = np.where(miss, seg, 0)
sid = np.arange(1, ns + 1)
seg_len = ndi.sum(miss, seg, sid)
order = sid[np.argsort(-seg_len)][:N_CARDS]
objs = ndi.find_objects(seg)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer

to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
h = int(CARD_M / PX)
html = ["<html><head><meta charset='utf-8'><title>Missed faults</title></head><body>",
        f"<h2>{exp} at threshold {T}: longest missed Well fault segments</h2>",
        "<p>Left: hillshade with the Well line (cyan). Right: model probability (0 to 1, colour bar), "
        "prediction above threshold outlined in red, Well line in cyan.</p>"]
for rank, s in enumerate(order, 1):
    sl = objs[s - 1]
    cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
    y0, y1 = max(cy - h, 0), min(cy + h, shape[0]); x0, x1 = max(cx - h, 0), min(cx + h, shape[1])
    if HAVE_DTM:
        zz = z[y0:y1, x0:x1]
        gy, gx = np.gradient(np.nan_to_num(zz, nan=np.nanmedian(zz)), PX)
        sl_ = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
        hs = np.sin(np.radians(45)) * np.cos(sl_) + np.cos(np.radians(45)) * np.sin(sl_) * np.cos(np.radians(315) - asp)
    else:
        hs = hs_full[y0:y1, x0:x1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].imshow(hs, cmap="gray")
    ax[0].contour(on[y0:y1, x0:x1], levels=[0.5], colors="cyan", linewidths=1)
    im = ax[1].imshow(prob[y0:y1, x0:x1], cmap="magma", vmin=0, vmax=1)
    ax[1].contour(pred[y0:y1, x0:x1], levels=[0.5], colors="red", linewidths=0.8)
    ax[1].contour(on[y0:y1, x0:x1], levels=[0.5], colors="cyan", linewidths=1)
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    m = seg[y0:y1, x0:x1] == s
    title = (f"#{rank} missed {seg_len[s-1]*PX:.0f} m of line | peak prob near line {float(np.median(peak[y0:y1, x0:x1][m])):.2f} "
             f"| relief {float(np.median(relief[y0:y1, x0:x1][m])):.1f} m")
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    png = f"miss_{rank:02d}.png"; fig.savefig(out / png, dpi=90); plt.close(fig)
    X, Y = rasterio.transform.xy(tr, cy, cx)
    lo, la = to_ll.transform(X, Y)
    url = f"https://www.google.com/maps/@{la:.6f},{lo:.6f},300m/data=!3m1!1e3"
    html.append(f"<h3>{title}</h3><p><a href='{url}'>satellite view {la:.5f}, {lo:.5f}</a></p><img src='{png}' width='950'>")
html.append("</body></html>")
(out / "cards.html").write_text("\n".join(html))
json.dump({"threshold": T, "line_px": int(on.sum()), "detected_share": float(hit.sum() / on.sum()),
           "peak_bins": labels, "peak_missed": hist(pk_miss).tolist(), "peak_detected": hist(pk_hit).tolist(),
           "peak_background": hist(bg_peak).tolist(),
           "median_peak": {"missed": float(np.median(pk_miss)), "background": float(np.median(bg_peak))}},
          open(out / "summary.json", "w"), indent=2)
print(f"\nwrote {out}/lines.csv, {len(order)} cards, {out}/cards.html")
