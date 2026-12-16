"""Full map evaluation on the Garlock (WGF) test blocks.

Why: the patch test (test.npz, 249 patches) counts overlapping pixels several
times and its size depends on the patch size. This script scores a full
probability map over the same test area, each pixel once, so models trained
with any patch size can be compared on equal terms.

How the test area is found: the block split of make_patches_wgf_v5.py is
reproduced exactly (SEED 42, the same rng draws as channel_stats, which depend
only on raster height, the same shuffle, the same four corner rule, the AOI
center test and the 95% valid test). The result is checked against test.npz:
the number of windows and every certain / approximate mask must match.

Usage (server):
    python eval_garlock_test.py <ground_dir> <prob.tif> <test.npz> [threshold]
ground_dir holds hillshade, slope, aspect_sin, aspect_cos, roughness .tif,
WGF_faults_only.gpkg (layer faults) and aoi.gpkg.

Metric = buffered_metrics of train_dino_wgf_v8.py on the full map:
    GT = certain or approximate lines buffered 2.5 m
    precision = pred within r px of GT / pred, recall = GT within r px of pred
    dilation = square window (2r+1). Scored inside test windows and valid pixels.
"""
import sys
from pathlib import Path

import numpy as np
import rasterio
import geopandas as gpd
from rasterio.windows import Window
from rasterio.features import rasterize
from shapely.geometry import Point
from scipy.ndimage import maximum_filter

CH = ["hillshade.tif", "slope.tif", "aspect_sin.tif", "aspect_cos.tif", "roughness.tif"]
BUFFER_M = 2.5
PATCH = 256
STRIDE = 128
MIN_VALID_FRAC = 0.95
BLOCK_PATCHES = 8
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
SAMPLE_ROWS = 200
THRESH = 0.41
RADII = (3, 10, 20, 40)
SWEEP = np.round(np.arange(0.20, 0.71, 0.05), 2)

gdir, prob_path, npz_path = map(Path, sys.argv[1:4])
if len(sys.argv) > 4:
    THRESH = float(sys.argv[4])

# ---------------- reproduce the v5 block split ----------------
rng = np.random.default_rng(SEED)
srcs = [rasterio.open(gdir / f) for f in CH]
for s in srcs:  # channel_stats draws: rng.choice(H, 200, replace=False) per channel
    rng.choice(s.height, size=min(SAMPLE_ROWS, s.height), replace=False)
ref = srcs[0]
H, W, tr = ref.height, ref.width, ref.transform

ys = list(range(0, H - PATCH + 1, STRIDE))
xs = list(range(0, W - PATCH + 1, STRIDE))
n_by = (H // STRIDE) // BLOCK_PATCHES + 2
n_bx = (W // STRIDE) // BLOCK_PATCHES + 2
block_ids = [(by, bx) for by in range(n_by) for bx in range(n_bx)]
rng.shuffle(block_ids)
n = len(block_ids)
n_train = int(n * SPLIT["train"]); n_val = int(n * SPLIT["val"])
block_split = {b: ("train" if k < n_train else "val" if k < n_train + n_val else "test")
               for k, b in enumerate(block_ids)}


def blk(i):
    return i // BLOCK_PATCHES


gdf = gpd.read_file(gdir / "WGF_faults_only.gpkg", layer="faults")
if gdf.crs.to_epsg() != ref.crs.to_epsg():
    gdf = gdf.to_crs(epsg=ref.crs.to_epsg())
buf = gdf.geometry.buffer(BUFFER_M)
geoms_cert = list(buf[gdf["fault_cls"] == "certain"])
geoms_appr = list(buf[gdf["fault_cls"] == "approximate"])
aoi = gpd.read_file(gdir / "aoi.gpkg").union_all() if (gdir / "aoi.gpkg").exists() else None
print(f"faults: certain {len(geoms_cert)}, approximate {len(geoms_appr)} | AOI {'yes' if aoi is not None else 'no'}")


def burn(geoms, shape, transform):
    if not geoms:
        return np.zeros(shape, np.uint8)
    return rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform,
                     fill=0, dtype="uint8")


test_windows = []
for yi, y in enumerate(ys):
    for xi, x in enumerate(xs):
        corners = {block_split[(blk(yi), blk(xi))], block_split[(blk(yi + 1), blk(xi))],
                   block_split[(blk(yi), blk(xi + 1))], block_split[(blk(yi + 1), blk(xi + 1))]}
        if corners != {"test"}:
            continue
        win = Window(x, y, PATCH, PATCH)
        if aoi is not None:
            cx, cy = rasterio.transform.xy(ref.window_transform(win), PATCH // 2, PATCH // 2)
            if not aoi.contains(Point(cx, cy)):
                continue
        valid = np.ones((PATCH, PATCH), bool)
        for s in srcs:
            a = s.read(1, window=win).astype(np.float32)
            v = np.isfinite(a)
            if s.nodata is not None:
                v &= a != s.nodata
            valid &= v
        if valid.mean() < MIN_VALID_FRAC:
            continue
        test_windows.append((y, x))

# ---------------- verify against test.npz ----------------
d = np.load(npz_path)
mc, ma = d["mask_certain"], d["mask_approx"]
print(f"test windows reproduced: {len(test_windows)} | test.npz: {len(mc)}")
assert len(test_windows) == len(mc), "split NOT reproduced: window count differs"
bad = 0
for k, (y, x) in enumerate(test_windows):
    wt = ref.window_transform(Window(x, y, PATCH, PATCH))
    if not (np.array_equal(burn(geoms_cert, (PATCH, PATCH), wt), mc[k])
            and np.array_equal(burn(geoms_appr, (PATCH, PATCH), wt), ma[k])):
        bad += 1
print(f"mask check: {len(test_windows) - bad} match, {bad} differ")
assert bad == 0, "split NOT reproduced: masks differ"
print("split reproduced exactly")

# ---------------- full map scoring ----------------
M = max(RADII) + 1
y0 = max(min(y for y, _ in test_windows) - M, 0)
x0 = max(min(x for _, x in test_windows) - M, 0)
y1 = min(max(y for y, _ in test_windows) + PATCH + M, H)
x1 = min(max(x for _, x in test_windows) + PATCH + M, W)
bw = Window(x0, y0, x1 - x0, y1 - y0)
shape = (y1 - y0, x1 - x0)
btr = ref.window_transform(bw)

region = np.zeros(shape, bool)
for y, x in test_windows:
    region[y - y0:y - y0 + PATCH, x - x0:x - x0 + PATCH] = True
valid = np.ones(shape, bool)
for s in srcs:
    a = s.read(1, window=bw).astype(np.float32)
    v = np.isfinite(a)
    if s.nodata is not None:
        v &= a != s.nodata
    valid &= v
evalm = region & valid

cert = burn(geoms_cert, shape, btr).astype(bool)
appr = burn(geoms_appr, shape, btr).astype(bool)
gt_all = cert | appr                      # GT outside the region still counts for precision dilation
gt = gt_all & evalm

with rasterio.open(prob_path) as r:
    assert (r.height, r.width) == (H, W) and r.transform.almost_equals(tr), "prob grid differs from channels"
    prob = r.read(1, window=bw).astype(np.float32)
print(f"scored pixels {int(evalm.sum())} ({evalm.sum() * 0.25 / 1e6:.3f} km2) | GT px {int(gt.sum())}")


def dil(a, r):
    return maximum_filter(a.astype(np.uint8), size=2 * r + 1) > 0


def score(t, r, gt_d=None):
    pred = (prob > t) & evalm
    gt_d = dil(gt_all, r) if gt_d is None else gt_d
    pd = dil(pred, r)
    p = (pred & gt_d).sum() / max(pred.sum(), 1)
    rc = (gt & pd).sum() / max(gt.sum(), 1)
    f1 = 2 * p * rc / (p + rc + 1e-8)
    rc_c = (cert & evalm & pd).sum() / max((cert & evalm).sum(), 1)
    rc_a = (appr & evalm & pd).sum() / max((appr & evalm).sum(), 1)
    return p, rc, f1, rc_c, rc_a, pred.sum() / max(evalm.sum(), 1)


print(f"\nthreshold {THRESH}")
for r in RADII:
    p, rc, f1, rc_c, rc_a, frac = score(THRESH, r)
    print(f"  r={r:2d} px ({r * 0.5:4.1f} m): bP {p:.3f}  bR {rc:.3f}  bF1 {f1:.3f}  "
          f"| recall certain {rc_c:.3f} approx {rc_a:.3f} | predicted area {100 * frac:.2f}%")
print("  (the patch test of v8 counts overlapping pixels several times; not the same counting)")

print("\nthreshold sweep at r=3 (information only; choose threshold on val, not here)")
gd3 = dil(gt_all, 3)
for t in SWEEP:
    p, rc, f1, *_ = score(t, 3, gd3)
    print(f"  t={t:.2f}: bP {p:.3f}  bR {rc:.3f}  bF1 {f1:.3f}")
