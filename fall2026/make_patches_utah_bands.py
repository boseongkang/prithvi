"""
Utah patch extraction with confidence classes (no patches discarded).
  Well -> mask_certain, Moderately -> mask_approx, Inferred -> mask_inferred (17 m band, ignore only).
  Usage: python make_patches_utah_bands.py pilot_b/ch utah_ri280_10k.gpkg patches_utahB_bands

Based on the original Utah extraction:

Based on make_patches_wgf_v5.py (same normalization, patch/stride, valid
fraction, block split with boundary dropping, train only background
subsampling). Differences:
  * labels: RI-280 lines. Well Constrained -> mask_certain (2.5 m buffer).
    mask_approx is all zeros (kept so train_dino_wgf_v8.py loads it unchanged).
  * ignore: patches touching the IGNORE_M buffer of Moderately / Inferred
    lines are dropped (the training script has no ignore mask).
  * split: train / val only. The held out test region is a different box
    (pilot_c), evaluated on the full map with eval_utah.py.

Run from ~/Desktop/phrithvi/utah:
    python make_patches_utah.py pilot_b/ch utah_ri280_10k.gpkg patches_utahB
Output: patches_utahB/{train,val}.npz
"""

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
import geopandas as gpd
from shapely.geometry import box

CHANNEL_FILES = [
    "hillshade.tif", "slope.tif", "aspect_sin.tif",
    "aspect_cos.tif", "roughness.tif",
]
BUFFER_M = 2.5
INF_BAND_M = 17.0       # Inferred traces become an ignore band of this half width (no positive)
import os
PATCH = int(os.environ.get("PATCH", "256"))
STRIDE = int(os.environ.get("STRIDE", str(PATCH // 2)))
MIN_VALID_FRAC = 0.95
BG_KEEP_FRAC_TRAIN = 0.30
BLOCK_PATCHES = int(os.environ.get("BLOCK_PATCHES", str(1024 // STRIDE)))  # block = 1024 px (512 m) at any patch size
SPLIT = {"train": 0.85, "val": 0.15}
SEED = 42
SAMPLE_ROWS = 200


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


def main(ch_dir, gpkg, out_dir):
    ch_dir, out_dir = Path(ch_dir), Path(out_dir)
    rng = np.random.default_rng(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    srcs = [rasterio.open(ch_dir / f) for f in CHANNEL_FILES]
    ref = srcs[0]
    H, W = ref.height, ref.width
    b = ref.bounds

    gdf = gpd.read_file(gpkg)
    if gdf.crs.to_epsg() != ref.crs.to_epsg():
        gdf = gdf.to_crs(epsg=ref.crs.to_epsg())
    gdf = gdf[gdf.intersects(box(b.left, b.bottom, b.right, b.top))]
    well = gdf[gdf.MappingConstraint == "Well Constrained"]
    mod = gdf[gdf.MappingConstraint == "Moderately Constrained"]
    inf = gdf[~gdf.MappingConstraint.isin(["Well Constrained", "Moderately Constrained"])]
    print(f"lines in box: Well {len(well)}, Moderately {len(mod)}, Inferred or other {len(inf)}")
    geoms_well = list(well.geometry.buffer(BUFFER_M))
    geoms_mod = list(mod.geometry.buffer(BUFFER_M))
    geoms_inf = list(inf.geometry.buffer(INF_BAND_M))

    stats = []
    for f in CHANNEL_FILES:
        lo, hi, nodata = channel_stats(ch_dir / f, SAMPLE_ROWS, rng)
        stats.append((lo, hi, nodata))
        print(f"{f:16s} p1={lo:.3f} p99={hi:.3f}")

    ys = list(range(0, H - PATCH + 1, STRIDE))
    xs = list(range(0, W - PATCH + 1, STRIDE))
    n_by = (H // STRIDE) // BLOCK_PATCHES + 2
    n_bx = (W // STRIDE) // BLOCK_PATCHES + 2
    block_ids = [(by, bx) for by in range(n_by) for bx in range(n_bx)]
    rng.shuffle(block_ids)
    n_train = int(len(block_ids) * SPLIT["train"])
    block_split = {bid: ("train" if k < n_train else "val") for k, bid in enumerate(block_ids)}

    def blk(i):
        return i // BLOCK_PATCHES

    keys = ("images", "mask_certain", "mask_approx", "mask_inferred")
    out = {s: {k: [] for k in keys} for s in SPLIT}
    counts = {s: {"fault": 0, "bg": 0} for s in SPLIT}
    dropped_boundary = 0

    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            corners = {block_split[(blk(yi), blk(xi))],
                       block_split[(blk(yi + 1), blk(xi))],
                       block_split[(blk(yi), blk(xi + 1))],
                       block_split[(blk(yi + 1), blk(xi + 1))]}
            if len(corners) != 1:
                dropped_boundary += 1
                continue
            split = corners.pop()

            win = Window(x, y, PATCH, PATCH)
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

            def burn(geoms):
                if not geoms:
                    return np.zeros((PATCH, PATCH), np.uint8)
                return rasterize([(g, 1) for g in geoms], out_shape=(PATCH, PATCH),
                                 transform=wtrans, fill=0, dtype="uint8")
            m_cert = burn(geoms_well)
            m_appr = burn(geoms_mod) * (1 - m_cert)
            m_inf = burn(geoms_inf)
            has_fault = bool(m_cert.any() or m_appr.any())
            if (not has_fault and split == "train"
                    and rng.random() > BG_KEEP_FRAC_TRAIN):
                continue

            out[split]["images"].append(chans)
            out[split]["mask_certain"].append(m_cert)
            out[split]["mask_approx"].append(m_appr)
            out[split]["mask_inferred"].append(m_inf)
            counts[split]["fault" if has_fault else "bg"] += 1

        if yi % 10 == 0:
            done = sum(len(o["images"]) for o in out.values())
            print(f"row {yi}/{len(ys)} kept={done}", flush=True)

    for src in srcs:
        src.close()

    print(f"boundary patches dropped: {dropped_boundary} (no patches dropped for Moderately or Inferred)")
    for split in SPLIT:
        if not out[split]["images"]:
            print(f"{split}: no patches")
            continue
        arrs = {k: np.stack(out[split][k]) for k in keys}
        np.savez_compressed(out_dir / f"{split}.npz",
                            images=arrs["images"].astype(np.float32),
                            mask_certain=arrs["mask_certain"].astype(np.uint8),
                            mask_approx=arrs["mask_approx"].astype(np.uint8),
                            mask_inferred=arrs["mask_inferred"].astype(np.uint8))
        c = counts[split]
        print(f"{split:5s}: {len(arrs['images']):5d} patches (fault {c['fault']}, bg {c['bg']})")
    print("done.")


if __name__ == "__main__":
    main(*sys.argv[1:4])
