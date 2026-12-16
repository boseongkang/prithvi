"""California patches from CGS Alquist-Priolo traces on OpenTopography lidar, split by FAULT ZONE.

Same patch rules as make_patches_utah_all.py (per raster 1..99 percentile normalization, PATCH / STRIDE,
95% valid, GT lines buffered 2.5 m, patches touching the 10 m buffer of non GT lines dropped, background
patches subsampled, one patch per STRIDE cell). Differences:
  * input: every ot_ch/<mosaic>/ folder from make_channels.py (ot_download.py mosaic -> make_channels one)
  * GT = CGS LINE_TYPE "Accurately Located". Measured position precision is about 10 m (toe_offset check,
    2026-10-07), so by default the lines go into the APPROXIMATE mask (LABEL=appr), not the certain mask.
  * split by fault zone: TEST zones are never cut into patches (scored on full maps), VAL zones give the
    validation patches, every other zone is train
  * leakage guards: patches within GUARD_M of any trace of a TEST zone are dropped; patches inside
    EXCLUDE_3310 boxes (areas held out as test sets, none by default) plus GUARD_M are dropped
  * writes <out>/<split>_images.npy (float16), _cert.npy, _appr.npy, patches.csv,
    and ca_test_mosaics.csv (mosaics of the TEST zones with their GT length, for eval_california.sh)

Usage (server, <work dir>/california, fault_env):
    python make_patches_california.py count patches_ca          # counts only
    python make_patches_california.py write patches_ca
    PATCH=512 python make_patches_california.py write patches_ca_p512
Env: TEST ("Hayward Fault Zone,Owens Valley Fault Zone,Elsinore Fault Zone"),
     VAL ("Calaveras Fault Zone,Panamint Valley Fault Zone"), LABEL (appr | cert), GUARD_M (1000),
     BG_KEEP (0.30), VAL_BG_KEEP (0.10), EXCLUDE_3310 ("minx,miny,maxx,maxy;..." in EPSG:3310)
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import box

CHANNEL_FILES = ["hillshade.tif", "slope.tif", "aspect_sin.tif", "aspect_cos.tif", "roughness.tif"]
GPKG, CH = "cgs_ap_traces.gpkg", Path("ot_ch")
FIELD, VALUE = "LINE_TYPE", "Accurately Located"
BUFFER_M, IGNORE_M, MIN_VALID_FRAC = 2.5, 10.0, 0.95
PATCH = int(os.environ.get("PATCH", "256"))
STRIDE = int(os.environ.get("STRIDE", str(PATCH // 2)))
BG_KEEP = float(os.environ.get("BG_KEEP", "0.30"))
VAL_BG_KEEP = float(os.environ.get("VAL_BG_KEEP", "0.10"))
GUARD_M = float(os.environ.get("GUARD_M", "1000"))
LABEL = os.environ.get("LABEL", "appr")
TEST = [s.strip() for s in os.environ.get("TEST", "Hayward Fault Zone,Owens Valley Fault Zone,Elsinore Fault Zone").split(",")]
VAL = [s.strip() for s in os.environ.get("VAL", "Calaveras Fault Zone,Panamint Valley Fault Zone").split(",")]
EXCLUDE_BOXES = [tuple(float(v) for v in b.split(",")) for b in
                 os.environ.get("EXCLUDE_3310", "").split(";") if b.strip()]
SEED, SAMPLE_ROWS = 42, 200
assert LABEL in ("appr", "cert")

mode, out_dir = sys.argv[1], Path(sys.argv[2])
write = mode == "write"
rng = np.random.default_rng(SEED)


def channel_stats(path):
    with rasterio.open(path) as src:
        H, W, nodata = src.height, src.width, src.nodata
        rows = rng.choice(H, size=min(SAMPLE_ROWS, H), replace=False)
        vals = []
        for r in sorted(rows):
            band = src.read(1, window=Window(0, int(r), W, 1)).astype(np.float32)
            v = np.isfinite(band)
            if nodata is not None:
                v &= band != nodata
            vals.append(band[v])
    vals = np.concatenate(vals)
    if vals.size == 0:
        return None
    return float(np.percentile(vals, 1)), float(np.percentile(vals, 99)), nodata


folders = sorted(p for p in CH.iterdir() if (p / "roughness.tif").exists())
if not folders:
    raise SystemExit("no channel folders in ot_ch")
# Mosaics come in different CRSs (SoCAL and B4: UTM 11N, NCAL: UTM 10N). All vector layers are
# reprojected per mosaic CRS (cached), never once for the first mosaic only.
lines0 = gpd.read_file(GPKG)
lines0["FAULT_ZONE"] = lines0.FAULT_ZONE.fillna("(no zone name)")
_geo = {}


def geo(crs):
    key = crs.to_string()
    if key not in _geo:
        ln = lines0.to_crs(crs)
        gt_ = ln[ln[FIELD].astype(str) == VALUE]
        tz_ = ln[ln.FAULT_ZONE.isin(TEST)].buffer(GUARD_M).union_all()
        vz_ = gt_[gt_.FAULT_ZONE.isin(VAL)].buffer(GUARD_M).union_all()
        ex_ = gpd.GeoSeries([box(*b) for b in EXCLUDE_BOXES], crs=3310).to_crs(crs).buffer(GUARD_M).union_all() \
            if EXCLUDE_BOXES else None
        _geo[key] = (ln, tz_, vz_, ex_)
        print(f"vector layers reprojected to {key}", flush=True)
    return _geo[key]


gt_all = lines0[lines0[FIELD].astype(str) == VALUE].to_crs(3310)
print(f"PATCH {PATCH} STRIDE {STRIDE} | label mask {LABEL} | test {TEST} | val {VAL} | guard {GUARD_M} m | "
      f"bg keep train {BG_KEEP} val {VAL_BG_KEEP} | GT lines {len(gt_all)} ({gt_all.length.sum() / 1000:.0f} km)")

tmp = out_dir / "tmp"
if write:
    tmp.mkdir(parents=True, exist_ok=True)
kept_cells = set()
CELL_M = STRIDE * 0.5
counts = {s: {"fault": 0, "bg": 0} for s in ("train", "val")}
files = []                      # (npz path, split of each patch in it)
rows_csv, test_rows = [], []
drop = {"not_metric_0p5": 0, "test_mosaic": 0, "guard": 0, "exclude": 0, "ignore": 0, "valid": 0, "duplicate": 0}

for fold in folders:
    srcs = [rasterio.open(fold / f) for f in CHANNEL_FILES]
    ref = srcs[0]
    H, W, b = ref.height, ref.width, ref.bounds
    unit = (ref.crs.linear_units or "").lower()
    if not unit.startswith("met") or abs(ref.res[0] - 0.5) > 0.01:
        # every rule here (0.5 m pixels, guard and buffer in metres, channel scales) assumes metric 0.5 m data;
        # SONOMA_LIDAR is US survey feet at 3 ft, so it is skipped rather than silently mis-scaled
        drop["not_metric_0p5"] += 1
        for s in srcs:
            s.close()
        print(f"{fold.name:34s} skipped: {unit} units, res {ref.res}", flush=True)
        continue
    bb = box(*b)
    lines, test_zone, val_zone, excl = geo(ref.crs)
    epsg = ref.crs.to_epsg() or 0
    sub = lines[lines.intersects(bb)]
    gt = sub[sub[FIELD].astype(str) == VALUE]
    # zone of the mosaic = zone with the longest GT length inside it (for the csv only)
    zone = "(none)"
    if len(gt):
        zone = gt.assign(km=gt.geometry.intersection(bb).length).groupby("FAULT_ZONE").km.sum().idxmax()
    if not test_zone.is_empty and bb.intersects(test_zone):
        gt_t = gt[gt.FAULT_ZONE.isin(TEST)]
        if len(gt_t):
            test_rows.append((fold.name, zone, round(gt_t.geometry.intersection(bb).length.sum() / 1000, 2)))
        if bb.difference(test_zone).is_empty or not len(gt[~gt.FAULT_ZONE.isin(TEST)]):
            drop["test_mosaic"] += 1
            for s in srcs:
                s.close()
            print(f"{fold.name:34s} test  skipped ({zone})", flush=True)
            continue
    stats = [channel_stats(fold / f) for f in CHANNEL_FILES]
    if any(s is None for s in stats):
        print(f"{fold.name}: no valid pixels"); continue
    tr = ref.transform

    def burn(geoms):
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if not geoms:
            return np.zeros((H, W), np.uint8)
        return rasterize(((g, 1) for g in geoms), out_shape=(H, W), transform=tr, fill=0, dtype="uint8")

    def integral(m):
        return np.pad(m.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def wsum(I, y, x):
        return I[y + PATCH, x + PATCH] - I[y, x + PATCH] - I[y + PATCH, x] + I[y, x]

    gtm = burn(gt.geometry.buffer(BUFFER_M))
    I_gt = integral(gtm)
    I_ign = integral(burn(sub[sub[FIELD].astype(str) != VALUE].geometry.buffer(IGNORE_M)))
    tz = test_zone.intersection(bb) if not test_zone.is_empty else test_zone
    I_test = integral(burn([tz]) if not tz.is_empty else np.zeros((H, W), np.uint8))
    ez = excl.intersection(bb) if excl is not None else None
    I_excl = integral(burn([ez])) if ez is not None and not ez.is_empty else None
    vz = val_zone.intersection(bb) if not val_zone.is_empty else val_zone
    I_val_zone = integral(burn([vz])) if not vz.is_empty else None
    sl = srcs[1].read(1)
    I_valid = integral((sl != stats[1][2]) if stats[1][2] is not None else np.isfinite(sl))
    del sl
    need = MIN_VALID_FRAC * PATCH * PATCH
    buf = {k: [] for k in ("images", "mask")}
    n_before = sum(c["fault"] + c["bg"] for c in counts.values())
    for y in range(0, H - PATCH + 1, STRIDE):
        for x in range(0, W - PATCH + 1, STRIDE):
            if wsum(I_test, y, x) > 0:
                drop["guard"] += 1; continue
            if I_excl is not None and wsum(I_excl, y, x) > 0:
                drop["exclude"] += 1; continue
            if wsum(I_valid, y, x) < need:
                drop["valid"] += 1; continue
            if wsum(I_ign, y, x) > 0:
                drop["ignore"] += 1; continue
            cx, cy = tr * (x + PATCH / 2, y + PATCH / 2)
            cell = (epsg, int(cx // CELL_M), int(cy // CELL_M))   # CRS in the key: UTM 10N and 11N coordinates overlap numerically
            if cell in kept_cells:
                drop["duplicate"] += 1; continue
            split = "val" if (I_val_zone is not None and wsum(I_val_zone, y, x) > 0) else "train"
            fault = wsum(I_gt, y, x) > 0
            if not fault and rng.random() > (BG_KEEP if split == "train" else VAL_BG_KEEP):
                continue
            kept_cells.add(cell)
            counts[split]["fault" if fault else "bg"] += 1
            rows_csv.append((split, zone, fold.name, x, y, round(cx, 1), round(cy, 1), int(fault)))
            if write:
                win = Window(x, y, PATCH, PATCH)
                chans = np.zeros((5, PATCH, PATCH), np.float32)
                for i, src in enumerate(srcs):
                    lo, hi, nd = stats[i]
                    a = src.read(1, window=win).astype(np.float32)
                    v = np.isfinite(a)
                    if nd is not None:
                        v &= a != nd
                    a = (np.clip(a, lo, hi) - lo) / (hi - lo + 1e-8)
                    a[~v] = 0.0
                    chans[i] = a
                buf["images"].append(chans.astype(np.float16)); buf["mask"].append(gtm[y:y + PATCH, x:x + PATCH].copy())
    for s in srcs:
        s.close()
    n_new = sum(c["fault"] + c["bg"] for c in counts.values()) - n_before
    if write and n_new:
        p = tmp / f"{fold.name}.npz"
        np.savez(p, images=np.stack(buf["images"]), mask=np.stack(buf["mask"]))
        files.append((p, [r[0] for r in rows_csv[-n_new:]]))
    print(f"{fold.name:34s} {zone[:28]:28s} kept {n_new:6d} | totals {counts}", flush=True)

print("dropped:", drop)
gb = PATCH * PATCH * 5 * 2 / 1e9
for s, c in counts.items():
    n = c["fault"] + c["bg"]
    print(f"{s}: {n} patches (fault {c['fault']}, bg {c['bg']}), images about {n * gb:.1f} GB (float16)")
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "ca_test_mosaics.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["mosaic", "zone", "gt_km"]); w.writerows(sorted(test_rows, key=lambda r: -r[2]))
print(f"test zone mosaics listed: {len(test_rows)} -> {out_dir / 'ca_test_mosaics.csv'}")

if write:
    with open(out_dir / "patches.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["split", "zone", "mosaic", "x", "y", "cx", "cy", "fault"]); w.writerows(rows_csv)
    # a shard can hold both splits (val zone inside a mostly train mosaic): route each patch by its split
    for split in ("train", "val"):
        n = counts[split]["fault"] + counts[split]["bg"]
        if n == 0:
            continue
        im = np.lib.format.open_memmap(out_dir / f"{split}_images.npy", mode="w+", dtype=np.float16, shape=(n, 5, PATCH, PATCH))
        ms = np.lib.format.open_memmap(out_dir / f"{split}_mask.npy", mode="w+", dtype=np.uint8, shape=(n, PATCH, PATCH))
        k = 0
        for p, splits in files:
            idx = np.array([i for i, s in enumerate(splits) if s == split])
            if idx.size == 0:
                continue
            z = np.load(p)
            im[k:k + idx.size] = z["images"][idx]; ms[k:k + idx.size] = z["mask"][idx]; k += idx.size
        im.flush(); ms.flush()
        assert k == n, (k, n)
        # GT goes to the chosen mask, the other mask stays empty (same files the training scripts read)
        zeros = np.zeros((n, PATCH, PATCH), np.uint8)
        if LABEL == "appr":
            os.replace(out_dir / f"{split}_mask.npy", out_dir / f"{split}_appr.npy"); np.save(out_dir / f"{split}_cert.npy", zeros)
        else:
            os.replace(out_dir / f"{split}_mask.npy", out_dir / f"{split}_cert.npy"); np.save(out_dir / f"{split}_appr.npy", zeros)
        print(f"wrote {split}: {n} patches")
    for p, _ in files:
        p.unlink()
    tmp.rmdir()
    print(f"done -> {out_dir}")
