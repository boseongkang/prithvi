"""
WGF (Garlock) patches at a larger patch size, same blocks as make_patches_wgf_v5.py.

Everything is v5 (normalization, AOI, 95% valid, four corner rule, train only
background subsampling, SEED 42) except PATCH / STRIDE / BLOCK_PATCHES.
The block size stays 1024 px (BLOCK_PATCHES * STRIDE), so the block grid, the
shuffle and therefore the train / val / test blocks are the same as v5.
Two checks before anything is saved:
  1. the block split equals the v5 split (computed independently)
  2. no train or val window overlaps any v5 test window (the 256 px windows
     that eval_garlock_test.py scores)

Usage (server, from <work dir>/utah):
    PATCH=512 python make_patches_wgf_big.py ../garlock_ground ../patches_wgf_p512
"""
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import Point

CHANNEL_FILES = ["hillshade.tif", "slope.tif", "aspect_sin.tif", "aspect_cos.tif", "roughness.tif"]
FAULT_GPKG = "WGF_faults_only.gpkg"
AOI_GPKG = "aoi.gpkg"
BUFFER_M = 2.5
PATCH = int(os.environ.get("PATCH", "512"))
STRIDE = int(os.environ.get("STRIDE", str(PATCH // 2)))
BLOCK_PATCHES = int(os.environ.get("BLOCK_PATCHES", str(1024 // STRIDE)))
MIN_VALID_FRAC = 0.95
BG_KEEP_FRAC_TRAIN = 0.30
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
SAMPLE_ROWS = 200
V5 = dict(PATCH=256, STRIDE=128, BLOCK_PATCHES=8)


def channel_stats(path, n_rows, rng):
    with rasterio.open(path) as src:
        H, W = src.height, src.width
        nodata = src.nodata
        rows = rng.choice(H, size=min(n_rows, H), replace=False)
        vals = []
        for r in sorted(rows):
            band = src.read(1, window=Window(0, int(r), W, 1)).astype(np.float32)
            v = np.isfinite(band)
            if nodata is not None:
                v &= band != nodata
            vals.append(band[v])
        vals = np.concatenate(vals)
    return float(np.percentile(vals, 1)), float(np.percentile(vals, 99)), nodata


def block_split_for(H, W, stride, block_patches, rng):
    n_by = (H // stride) // block_patches + 2
    n_bx = (W // stride) // block_patches + 2
    ids = [(by, bx) for by in range(n_by) for bx in range(n_bx)]
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * SPLIT["train"]); n_val = int(n * SPLIT["val"])
    return {b: ("train" if k < n_train else "val" if k < n_train + n_val else "test")
            for k, b in enumerate(ids)}


def corner_split(split_map, yi, xi, block_patches):
    b = lambda i: i // block_patches
    c = {split_map[(b(yi), b(xi))], split_map[(b(yi + 1), b(xi))],
         split_map[(b(yi), b(xi + 1))], split_map[(b(yi + 1), b(xi + 1))]}
    return c.pop() if len(c) == 1 else None


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    gdf = gpd.read_file(data_dir / FAULT_GPKG, layer="faults")
    buf = gdf.geometry.buffer(BUFFER_M)
    geoms_cert = list(buf[gdf["fault_cls"] == "certain"])
    geoms_appr = list(buf[gdf["fault_cls"] == "approximate"])
    aoi = gpd.read_file(data_dir / AOI_GPKG).union_all() if (data_dir / AOI_GPKG).exists() else None
    print(f"PATCH {PATCH} STRIDE {STRIDE} BLOCK_PATCHES {BLOCK_PATCHES} | AOI {'yes' if aoi is not None else 'no'}")

    stats = []
    for f in CHANNEL_FILES:
        stats.append(channel_stats(data_dir / f, SAMPLE_ROWS, rng))
    srcs = [rasterio.open(data_dir / f) for f in CHANNEL_FILES]
    ref = srcs[0]
    H, W = ref.height, ref.width

    split_big = block_split_for(H, W, STRIDE, BLOCK_PATCHES, rng)

    # independent v5 split: same seed, same stats draws, v5 grid
    rng5 = np.random.default_rng(SEED)
    for s in srcs:
        rng5.choice(s.height, size=min(SAMPLE_ROWS, s.height), replace=False)
    split_v5 = block_split_for(H, W, V5["STRIDE"], V5["BLOCK_PATCHES"], rng5)
    assert split_big == split_v5, "block split differs from v5: test area would leak"
    print("check 1: block split identical to v5")

    def in_aoi(win):
        if aoi is None:
            return True
        cx, cy = rasterio.transform.xy(ref.window_transform(win), win.height // 2, win.width // 2)
        return aoi.contains(Point(cx, cy))

    def valid_frac(win):
        v = np.ones((win.height, win.width), bool)
        for s in srcs:
            a = s.read(1, window=win).astype(np.float32)
            ok = np.isfinite(a)
            if s.nodata is not None:
                ok &= a != s.nodata
            v &= ok
        return v.mean()

    # v5 test windows (what eval_garlock_test.py scores)
    p5, s5 = V5["PATCH"], V5["STRIDE"]
    test5 = np.zeros((H, W), bool)
    for yi, y in enumerate(range(0, H - p5 + 1, s5)):
        for xi, x in enumerate(range(0, W - p5 + 1, s5)):
            if corner_split(split_v5, yi, xi, V5["BLOCK_PATCHES"]) != "test":
                continue
            win = Window(x, y, p5, p5)
            if in_aoi(win) and valid_frac(win) >= MIN_VALID_FRAC:
                test5[y:y + p5, x:x + p5] = True
    print(f"v5 test area: {test5.sum() * 0.25 / 1e6:.3f} km2")

    keys = ("images", "mask_certain", "mask_approx")
    out = {s: {k: [] for k in keys} for s in SPLIT}
    counts = {s: {"fault": 0, "bg": 0} for s in SPLIT}
    leaks = 0
    ys = list(range(0, H - PATCH + 1, STRIDE))
    xs = list(range(0, W - PATCH + 1, STRIDE))
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            split = corner_split(split_big, yi, xi, BLOCK_PATCHES)
            if split is None:
                continue
            win = Window(x, y, PATCH, PATCH)
            if not in_aoi(win):
                continue
            wtrans = ref.window_transform(win)
            chans = np.zeros((5, PATCH, PATCH), dtype=np.float32)
            valid = np.ones((PATCH, PATCH), dtype=bool)
            for i, src in enumerate(srcs):
                lo, hi, nodata = stats[i]
                a = src.read(1, window=win).astype(np.float32)
                v = np.isfinite(a)
                if nodata is not None:
                    v &= a != nodata
                valid &= v
                a = np.clip(a, lo, hi)
                a = (a - lo) / (hi - lo + 1e-8)
                a[~v] = 0.0
                chans[i] = a
            if valid.mean() < MIN_VALID_FRAC:
                continue
            if split != "test" and test5[y:y + PATCH, x:x + PATCH].any():
                leaks += 1
            m_cert = rasterize([(g, 1) for g in geoms_cert], out_shape=(PATCH, PATCH),
                               transform=wtrans, fill=0, dtype="uint8")
            m_appr = rasterize([(g, 1) for g in geoms_appr], out_shape=(PATCH, PATCH),
                               transform=wtrans, fill=0, dtype="uint8")
            has_fault = bool(m_cert.any() or m_appr.any())
            if not has_fault and split == "train" and rng.random() > BG_KEEP_FRAC_TRAIN:
                continue
            out[split]["images"].append(chans)
            out[split]["mask_certain"].append(m_cert)
            out[split]["mask_approx"].append(m_appr)
            counts[split]["fault" if has_fault else "bg"] += 1
        if yi % 10 == 0:
            print(f"row {yi}/{len(ys)} kept={sum(len(o['images']) for o in out.values())}", flush=True)

    print(f"check 2: train/val windows touching the v5 test area: {leaks}")
    assert leaks == 0, "train or val overlaps the test area"
    for split in SPLIT:
        if not out[split]["images"]:
            print(f"{split}: no patches"); continue
        arrs = {k: np.stack(out[split][k]) for k in keys}
        np.savez_compressed(out_dir / f"{split}.npz", images=arrs["images"].astype(np.float32),
                            mask_certain=arrs["mask_certain"].astype(np.uint8),
                            mask_approx=arrs["mask_approx"].astype(np.uint8))
        c = counts[split]
        print(f"{split:5s}: {len(arrs['images']):5d} patches (fault {c['fault']}, bg {c['bg']})")
    print("done.")


if __name__ == "__main__":
    main(*sys.argv[1:3])
