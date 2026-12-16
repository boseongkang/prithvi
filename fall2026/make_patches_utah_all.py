"""Utah patches from every section, split by SECTION (not by random blocks).

Same patch rules as make_patches_utah.py (per raster 1..99 percentile normalization,
PATCH / STRIDE, 95% valid, Well Constrained -> mask_certain with 2.5 m buffer, patches
touching the 10 m buffer of Moderately / Inferred lines dropped, 30% of background
patches kept in train). Differences:
  * input: every ugrc/ch/<Section>_<k>/ folder from make_channels.py
  * split by section: TEST sections are never cut into patches (scored on full maps),
    VAL sections give the validation patches, all other sections are train
  * leakage guard: any patch within GUARD_M of a TEST section corridor is dropped
  * mosaics overlap where corridors meet: a patch whose centre is within STRIDE of an
    already kept patch centre is skipped
  * writes the memory mapped .npy files the training scripts read directly
    (<out>/<split>_images.npy, _cert.npy, _appr.npy) plus patches.csv (where every patch came from)

Usage (server, <work dir>/utah, fault_env):
    python make_patches_utah_all.py count patches_utahW        # counts and size only
    python make_patches_utah_all.py write patches_utahW
    PATCH=512 python make_patches_utah_all.py write patches_utahW_p512
Env: TEST (default "Weber,Nephi"), VAL (default "Malad City,Clarkston Mountain"), GUARD_M (500), BG_KEEP (0.30), VAL_BG_KEEP (0.10)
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
GPKG, CORR, CH = "utah_ri280_10k.gpkg", "utah_corridor.gpkg", Path("ugrc/ch")
BUFFER_M, IGNORE_M, MIN_VALID_FRAC = 2.5, 10.0, 0.95
PATCH = int(os.environ.get("PATCH", "256"))
STRIDE = int(os.environ.get("STRIDE", str(PATCH // 2)))
BG_KEEP = float(os.environ.get("BG_KEEP", "0.30"))
VAL_BG_KEEP = float(os.environ.get("VAL_BG_KEEP", "0.10"))   # val keeps fewer background patches so each epoch's validation stays fast
GUARD_M = float(os.environ.get("GUARD_M", "500"))
TEST = [s.strip() for s in os.environ.get("TEST", "Weber,Nephi").split(",")]
VAL = [s.strip() for s in os.environ.get("VAL", "Malad City,Clarkston Mountain").split(",")]
SEED, SAMPLE_ROWS = 42, 200

mode, out_dir = sys.argv[1], Path(sys.argv[2])
write = mode == "write"
rng = np.random.default_rng(SEED)


def section_of(folder):
    name = folder.name.rsplit("_", 1)[0].replace("_", " ")
    for s in TEST + VAL:
        if name.startswith(s):
            return name, ("test" if s in TEST else "val")
    return name, "train"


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
with rasterio.open(folders[0] / CHANNEL_FILES[0]) as r:
    crs = r.crs
lines = gpd.read_file(GPKG).to_crs(crs)
corr = gpd.read_file(CORR).to_crs(crs)
test_zone = corr[corr.SectionName.apply(lambda s: any(str(s).startswith(t) for t in TEST))].buffer(GUARD_M).union_all()
print(f"PATCH {PATCH} STRIDE {STRIDE} | test {TEST} | val {VAL} | guard {GUARD_M} m | bg keep train {BG_KEEP} val {VAL_BG_KEEP}")

tmp = out_dir / "tmp"
if write:
    tmp.mkdir(parents=True, exist_ok=True)
kept_cells = set()         # one kept patch per STRIDE x STRIDE cell of map coordinates
CELL_M = STRIDE * 0.5      # metres (0.5 m pixels)
counts = {s: {"fault": 0, "bg": 0} for s in ("train", "val")}
shards = {"train": [], "val": []}
rows_csv = []
drop = {"test_section": 0, "guard": 0, "ignore": 0, "valid": 0, "duplicate": 0}

for fold in folders:
    sec, split = section_of(fold)
    if split == "test":
        drop["test_section"] += 1
        continue
    srcs = [rasterio.open(fold / f) for f in CHANNEL_FILES]
    ref = srcs[0]
    H, W, b = ref.height, ref.width, ref.bounds
    stats = [channel_stats(fold / f) for f in CHANNEL_FILES]
    if any(s is None for s in stats):
        print(f"{fold.name}: no valid pixels"); continue
    sub = lines[lines.intersects(box(*b))]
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

    # whole mosaic masks once, then O(1) window sums (much faster than per window geometry)
    well = burn(sub[sub.MappingConstraint == "Well Constrained"].geometry.buffer(BUFFER_M))
    I_well = integral(well)
    I_ign = integral(burn(sub[sub.MappingConstraint != "Well Constrained"].geometry.buffer(IGNORE_M)))
    tz = test_zone.intersection(box(*b)) if not test_zone.is_empty else test_zone
    I_test = integral(burn([tz]) if not tz.is_empty else np.zeros((H, W), np.uint8))
    sl = srcs[1].read(1)
    I_val = integral((sl != stats[1][2]) if stats[1][2] is not None else np.isfinite(sl))
    del sl
    need = MIN_VALID_FRAC * PATCH * PATCH
    buf = {k: [] for k in ("images", "cert")}
    n_before = sum(c["fault"] + c["bg"] for c in counts.values())
    for y in range(0, H - PATCH + 1, STRIDE):
        for x in range(0, W - PATCH + 1, STRIDE):
            if wsum(I_test, y, x) > 0:
                drop["guard"] += 1; continue
            if wsum(I_val, y, x) < need:
                drop["valid"] += 1; continue
            if wsum(I_ign, y, x) > 0:
                drop["ignore"] += 1; continue
            cx, cy = tr * (x + PATCH / 2, y + PATCH / 2)
            cell = (int(cx // CELL_M), int(cy // CELL_M))
            if cell in kept_cells:
                drop["duplicate"] += 1; continue
            fault = wsum(I_well, y, x) > 0
            if not fault and rng.random() > (BG_KEEP if split == "train" else VAL_BG_KEEP):
                continue
            kept_cells.add(cell)
            counts[split]["fault" if fault else "bg"] += 1
            rows_csv.append((split, sec, fold.name, x, y, round(cx, 1), round(cy, 1), int(fault)))
            win = Window(x, y, PATCH, PATCH)
            cert = well[y:y + PATCH, x:x + PATCH].copy()
            if write:
                chans = np.zeros((5, PATCH, PATCH), np.float32)
                ok = np.ones((PATCH, PATCH), bool)
                for i, src in enumerate(srcs):
                    lo, hi, nd = stats[i]
                    a = src.read(1, window=win).astype(np.float32)
                    v = np.isfinite(a)
                    if nd is not None:
                        v &= a != nd
                    ok &= v
                    a = (np.clip(a, lo, hi) - lo) / (hi - lo + 1e-8)
                    a[~v] = 0.0
                    chans[i] = a
                buf["images"].append(chans); buf["cert"].append(cert)
    for s in srcs:
        s.close()
    n_new = sum(c["fault"] + c["bg"] for c in counts.values()) - n_before
    if write and n_new:
        p = tmp / f"{fold.name}.npz"
        np.savez(p, images=np.stack(buf["images"]), cert=np.stack(buf["cert"]))
        shards[split].append(p)
    print(f"{fold.name:34s} {split:5s} kept {n_new:6d} | totals {counts}", flush=True)

print("dropped:", drop)
gb = PATCH * PATCH * 5 * 4 / 1e9
for s, c in counts.items():
    n = c["fault"] + c["bg"]
    print(f"{s}: {n} patches (fault {c['fault']}, bg {c['bg']}), images about {n * gb:.1f} GB")

if write:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "patches.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["split", "section", "mosaic", "x", "y", "cx", "cy", "fault"]); w.writerows(rows_csv)
    for split, files in shards.items():
        n = counts[split]["fault"] + counts[split]["bg"]
        if n == 0:
            continue
        im = np.lib.format.open_memmap(out_dir / f"{split}_images.npy", mode="w+", dtype=np.float32, shape=(n, 5, PATCH, PATCH))
        ce = np.lib.format.open_memmap(out_dir / f"{split}_cert.npy", mode="w+", dtype=np.uint8, shape=(n, PATCH, PATCH))
        k = 0
        for f in files:
            z = np.load(f)
            m = len(z["images"])
            im[k:k + m] = z["images"]; ce[k:k + m] = z["cert"]; k += m
        im.flush(); ce.flush()
        np.save(out_dir / f"{split}_appr.npy", np.zeros((n, PATCH, PATCH), np.uint8))
        assert k == n, (k, n)
        print(f"wrote {split}: {n} patches")
    for f in tmp.glob("*.npz"):
        f.unlink()
    tmp.rmdir()
    print(f"done -> {out_dir}")
