"""Training patches from ONE half of the central Garlock block (unpublished expert mapping), the other half
stays a clean test. The block is split by easting at SPLIT_X with a GUARD_M wide no patch strip in between,
so no training patch footprint touches the test half.

Labels (column 'eval' written by prep_garlock_central.py):
  pos            Holocene certain + certain but approximate -> cert mask, 2.5 m buffer (same as Utah Well)
  everything else (Pleistocene, probable, possible, no recency) -> WEAK lines:
     WEAK=drop    patches touching their 10 m buffer are dropped (the rule used for Utah Moderately/Inferred)
     WEAK=ignore  patches are kept and the 10 m buffer is written to train_inf.npy (needs IGNORE_INF=1 in
                  train_dino_next.py so those pixels leave the loss; merge_patches.py carries the file)
Patch rules as make_patches_utah_all.py: per raster 1..99 percentile normalization (200 sampled rows), PATCH and
STRIDE, 95% valid pixels, patch fully inside the training half, BG_KEEP of the background patches, one patch per
STRIDE cell. Output: <out>/train_images.npy (float16), train_cert.npy, train_appr.npy (zeros), [train_inf.npy],
patches.csv. Also writes <GC>/garlock_central_split.gpkg (layers train_half, test_half) and <GC>/dtm_test.tif
(DTM masked to the test half, for area_match.py / eval_garlock_central.sh DTM=...).

Usage (server, <work dir>/utah, fault_env):
    python make_patches_garlock_central.py count ../garlock_central          # counts only, both WEAK modes
    WEAK=drop   PATCH=512 python make_patches_garlock_central.py write ../garlock_central patches_gc_west_p512
Env: TRAIN_HALF (west | east, default west), SPLIT_X (easting of the split in the CRS of the DTM, required), GUARD_M (500),
     PATCH (512), STRIDE (PATCH // 2), BG_KEEP (0.30), WEAK (drop | ignore, default drop)
"""
import csv
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize, geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import box as sbox

CHANNEL_FILES = ["hillshade.tif", "slope.tif", "aspect_sin.tif", "aspect_cos.tif", "roughness.tif"]
BUFFER_M, IGNORE_M, MIN_VALID_FRAC = 2.5, 10.0, 0.95
PATCH = int(os.environ.get("PATCH", "512"))
STRIDE = int(os.environ.get("STRIDE", str(PATCH // 2)))
BG_KEEP = float(os.environ.get("BG_KEEP", "0.30"))
TRAIN_HALF = os.environ.get("TRAIN_HALF", "west")
SPLIT_X = float(os.environ["SPLIT_X"])
GUARD_M = float(os.environ.get("GUARD_M", "500"))
WEAK = os.environ.get("WEAK", "drop")
SEED, SAMPLE_ROWS = 42, 200
assert TRAIN_HALF in ("west", "east") and WEAK in ("drop", "ignore")

mode = sys.argv[1]
gc = Path(sys.argv[2])
write = mode == "write"
out_dir = Path(sys.argv[3]) if write else None
rng = np.random.default_rng(SEED)
ch = gc / "ch"

# ---------------------------------------------------------------- geometry: box, halves, lines
src_g = gc / "garlock_central_eval.gpkg"
assert src_g.exists(), f"{src_g} missing: run prep_garlock_central.py first"
with rasterio.open(ch / CHANNEL_FILES[1]) as r:
    crs, full_tr, FH, FW = r.crs, r.transform, r.height, r.width
box_poly = gpd.read_file(gc / "garlock_central_expert.gpkg", layer="box").to_crs(crs).union_all()
lines = gpd.read_file(src_g).to_crs(crs)
BIG = 1e8
west = box_poly.intersection(sbox(-BIG, -BIG, SPLIT_X - GUARD_M / 2, BIG))
east = box_poly.intersection(sbox(SPLIT_X + GUARD_M / 2, -BIG, BIG, BIG))
train_poly, test_poly = (west, east) if TRAIN_HALF == "west" else (east, west)
pos = lines[lines["eval"] == "pos"]
weak = lines[lines["eval"] != "pos"]
print(f"PATCH {PATCH} STRIDE {STRIDE} | train half {TRAIN_HALF} (x {'<' if TRAIN_HALF == 'west' else '>'} {SPLIT_X:.0f}, "
      f"guard {GUARD_M:.0f} m) | WEAK {WEAK} | bg keep {BG_KEEP}")
for name, poly in (("train", train_poly), ("test", test_poly)):
    print(f"  {name} half: {poly.area / 1e6:.2f} km2, pos {pos.intersection(poly).length.sum() / 1000:.2f} km, "
          f"weak {weak.intersection(poly).length.sum() / 1000:.2f} km")
gpd.GeoDataFrame({"half": ["train", "test"], "which": [TRAIN_HALF, "east" if TRAIN_HALF == "west" else "west"]},
                 geometry=[train_poly, test_poly], crs=crs).to_file(gc / "garlock_central_split.gpkg", driver="GPKG")

# ---------------------------------------------------------------- window of the training half (memory)
tb = train_poly.bounds
win = from_bounds(*tb, full_tr).round_offsets().round_lengths()
x0, y0 = max(int(win.col_off) - PATCH, 0), max(int(win.row_off) - PATCH, 0)
x1, y1 = min(int(win.col_off + win.width) + PATCH, FW), min(int(win.row_off + win.height) + PATCH, FH)
win = Window(x0, y0, x1 - x0, y1 - y0)
H, W = int(win.height), int(win.width)
tr = rasterio.windows.transform(win, full_tr)


def channel_stats(path):
    with rasterio.open(path) as src:
        rows = rng.choice(src.height, size=min(SAMPLE_ROWS, src.height), replace=False)
        vals = []
        for rr in sorted(rows):
            band = src.read(1, window=Window(0, int(rr), src.width, 1)).astype(np.float32)
            v = np.isfinite(band)
            if src.nodata is not None:
                v &= band != src.nodata
            vals.append(band[v])
    vals = np.concatenate(vals)
    return float(np.percentile(vals, 1)), float(np.percentile(vals, 99)), src.nodata


def burn(geoms):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros((H, W), np.uint8)
    return rasterize(((g, 1) for g in geoms), out_shape=(H, W), transform=tr, fill=0, dtype="uint8")


def integral(m):
    return np.pad(m.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def wsum(I, y, x):
    return I[y + PATCH, x + PATCH] - I[y, x + PATCH] - I[y + PATCH, x] + I[y, x]


stats = [channel_stats(ch / f) for f in CHANNEL_FILES]
cert_full = burn(pos.geometry.buffer(BUFFER_M))
I_cert = integral(cert_full)
weak_full = burn(weak.geometry.buffer(IGNORE_M))
I_weak = integral(weak_full)
I_in = integral(~geometry_mask([train_poly], out_shape=(H, W), transform=tr))     # 1 inside the training half
with rasterio.open(ch / CHANNEL_FILES[1]) as r:
    sl = r.read(1, window=win)
    I_val = integral(sl != r.nodata if r.nodata is not None else np.isfinite(sl))
del sl
need = MIN_VALID_FRAC * PATCH * PATCH
drop = {"outside_half": 0, "valid": 0, "weak": 0}
counts = {"fault": 0, "bg": 0}
kept, rows_csv = [], []
n_weak_touch = {"fault": 0, "bg": 0}
for y in range(0, H - PATCH + 1, STRIDE):
    for x in range(0, W - PATCH + 1, STRIDE):
        if wsum(I_in, y, x) < PATCH * PATCH:
            drop["outside_half"] += 1; continue
        if wsum(I_val, y, x) < need:
            drop["valid"] += 1; continue
        fault = wsum(I_cert, y, x) > 0
        touches_weak = wsum(I_weak, y, x) > 0
        if touches_weak:
            n_weak_touch["fault" if fault else "bg"] += 1
            if WEAK == "drop":
                drop["weak"] += 1; continue
        if not fault and rng.random() > BG_KEEP:
            continue
        counts["fault" if fault else "bg"] += 1
        cx, cy = tr * (x + PATCH / 2, y + PATCH / 2)
        rows_csv.append(("train", "central_garlock_" + TRAIN_HALF, "gc", x + x0, y + y0, round(cx, 1), round(cy, 1), int(fault)))
        kept.append((y, x, fault))
print(f"windows dropped: {drop} | kept: {counts} | patches touching a weak line (before drop/keep): {n_weak_touch}")
gb = PATCH * PATCH * 5 * 2 / 1e9
print(f"train: {len(kept)} patches (fault {counts['fault']}, bg {counts['bg']}), images about {len(kept) * gb:.2f} GB (float16)")
if not write:
    sys.exit(0)

# ---------------------------------------------------------------- write
out_dir.mkdir(parents=True, exist_ok=True)
n = len(kept)
im = np.lib.format.open_memmap(out_dir / "train_images.npy", mode="w+", dtype=np.float16, shape=(n, 5, PATCH, PATCH))
cert = np.zeros((n, PATCH, PATCH), np.uint8)
inf = np.zeros((n, PATCH, PATCH), np.uint8) if WEAK == "ignore" else None
srcs = [rasterio.open(ch / f) for f in CHANNEL_FILES]
for k, (y, x, fault) in enumerate(kept):
    w = Window(x + x0, y + y0, PATCH, PATCH)
    chans = np.zeros((5, PATCH, PATCH), np.float32)
    for i, src in enumerate(srcs):
        lo, hi, nd = stats[i]
        a = src.read(1, window=w).astype(np.float32)
        v = np.isfinite(a)
        if nd is not None:
            v &= a != nd
        a = (np.clip(a, lo, hi) - lo) / (hi - lo + 1e-8)
        a[~v] = 0.0
        chans[i] = a
    im[k] = chans.astype(np.float16)
    cert[k] = cert_full[y:y + PATCH, x:x + PATCH]
    if inf is not None:
        inf[k] = weak_full[y:y + PATCH, x:x + PATCH] & (cert[k] == 0)
    if k % 100 == 0:
        print(f"  {k}/{n}", flush=True)
for s in srcs:
    s.close()
im.flush(); del im
np.save(out_dir / "train_cert.npy", cert)
np.save(out_dir / "train_appr.npy", np.zeros_like(cert))
if inf is not None:
    np.save(out_dir / "train_inf.npy", inf)
with open(out_dir / "patches.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["split", "zone", "mosaic", "x", "y", "cx", "cy", "fault"]); wr.writerows(rows_csv)

# DTM of the test half only (nodata elsewhere), for the area matched evaluation of the held out half
with rasterio.open(gc / "output_be.tif") as r:
    prof = r.profile.copy()
    prof.update(driver="GTiff", dtype="float32", nodata=-9999.0, compress="lzw", tiled=True,
                blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    n_valid = 0
    with rasterio.open(gc / "dtm_test.tif", "w", **prof) as dst:
        for r0 in range(0, r.height, 2000):
            bw = Window(0, r0, r.width, min(2000, r.height - r0))
            z = r.read(1, window=bw, masked=True)
            outside = geometry_mask([test_poly], out_shape=(bw.height, bw.width), transform=r.window_transform(bw))
            bad = np.ma.getmaskarray(z) | ~np.isfinite(z.filled(np.nan)) | outside
            dst.write(np.where(bad, -9999.0, z.filled(-9999.0)).astype(np.float32), 1, window=bw)
            n_valid += int((~bad).sum())
print(f"test half DTM: {n_valid * 0.25 / 1e6:.2f} km2 with lidar -> {gc / 'dtm_test.tif'}")
print(f"done -> {out_dir}")
