"""External evaluation of a fault probability map against RI-280 lines.

Usage (from ~/Desktop/phrithvi/utah):
    python eval_utah.py pilot_b/utah_pred_prob_v8.tif pilot_b/output_be.tif pilot_b.gpkg [threshold]

Metric = buffered_metrics() of train_dino_wgf_v8.py, applied to the full map:
  GT      = Well Constrained lines buffered 2.5 m (BUFFER_M of make_patches_wgf_v5.py)
  pred    = prob > THRESH (0.41, v8 best_threshold)
  b_precision = pred pixels within r px of GT / pred pixels
  b_recall    = GT pixels within r px of pred / GT pixels
  dilation = square window (2r+1), same as F.max_pool2d in the training script
Excluded from both: DTM NoData, and IGNORE_M around Moderately / Inferred lines
(faults exist there but are not in the Well label, so they are neither GT nor FP).
r = 3 px (1.5 m, the reported tolerance); 10 and 20 px (5, 10 m) as sensitivity.
Differences from the Garlock test number: full map instead of patches, no TTA.
"""
import os
import sys

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box
from scipy.ndimage import maximum_filter

THRESH = 0.41
BUFFER_M = 2.5
IGNORE_M = 10.0
RADII = (3, 10, 20)
SWEEP = np.round(np.arange(0.20, 0.71, 0.05), 2)

prob_path, dtm_path, gpkg_path = sys.argv[1:4]
if len(sys.argv) > 4:
    THRESH = float(sys.argv[4])

with rasterio.open(prob_path) as r:
    prob = r.read(1).astype(np.float32)
    tr, shape, crs = r.transform, (r.height, r.width), r.crs
with rasterio.open(dtm_path) as r:
    assert (r.height, r.width) == shape and r.transform.almost_equals(tr), "grid mismatch"
    z = r.read(1, masked=True)
valid = ~np.ma.getmaskarray(z) & np.isfinite(z.filled(np.nan))

g = gpd.read_file(gpkg_path)
e_r, e_g = crs.to_epsg(), g.crs.to_epsg()
if e_r and e_g and e_r != e_g:
    g = g.to_crs(epsg=e_r)
bounds = box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f)
g = g[g.intersects(bounds)]
FIELD, VALUE = os.environ.get("FIELD", "MappingConstraint"), os.environ.get("VALUE", "Well Constrained")
well = g[g[FIELD].astype(str) == VALUE]       # GT lines (Utah: Well Constrained; CGS: FIELD=LINE_TYPE VALUE="Accurately Located")
other = g[g[FIELD].astype(str) != VALUE]      # ignored around IGNORE_M


def burn(geoms):
    geoms = [x for x in geoms if not x.is_empty]
    if not geoms:
        return np.zeros(shape, bool)
    return rasterize(((x, 1) for x in geoms), out_shape=shape, transform=tr, dtype="uint8").astype(bool)


gt = burn(well.geometry.buffer(BUFFER_M)) & valid
ignore = burn(other.geometry.buffer(IGNORE_M)) & ~gt
evalm = valid & ~ignore
print(f"lines: Well {len(well)}, Moderately/Inferred {len(other)} | valid {100 * valid.mean():.1f}% "
      f"| ignore {100 * ignore.mean():.2f}% | GT px {int(gt.sum())}")


def dil(a, r):
    return maximum_filter(a.astype(np.uint8), size=2 * r + 1) > 0


def metrics(thr, r, gt_d=None):
    pred = (prob > thr) & evalm
    gt_d = dil(gt, r) if gt_d is None else gt_d
    p = (pred & gt_d).sum() / max(pred.sum(), 1)
    rc = (gt & dil(pred, r)).sum() / max(gt.sum(), 1)
    f1 = 2 * p * rc / (p + rc + 1e-8)
    return p, rc, f1, pred.mean()


print(f"\nthreshold {THRESH}")
for r in RADII:
    p, rc, f1, frac = metrics(THRESH, r)
    print(f"  r={r:2d} px ({r * 0.5:4.1f} m): bP {p:.3f}  bR {rc:.3f}  bF1 {f1:.3f}  | predicted area {100 * frac:.2f}%")
print("  (compare with the Garlock patch test of the same model)")

print("\nthreshold sweep at r=3 (information only; do not pick a threshold on this test region)")
gt_d3 = dil(gt, 3)
for t in SWEEP:
    p, rc, f1, frac = metrics(t, 3, gt_d3)
    print(f"  t={t:.2f}: bP {p:.3f}  bR {rc:.3f}  bF1 {f1:.3f}  area {100 * frac:.2f}%")
