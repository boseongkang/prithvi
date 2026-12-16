"""Shape filter on existing probability maps (no training).

Idea: a fault trace is long and thin; most Utah false positives are compact blobs at
slope breaks. Each connected component of (prob > threshold) gets two shape numbers
from its pixel covariance (same as an ellipse fit):
    length     = sqrt(12 * largest eigenvalue)  in metres (exact for a straight line)
    elongation = sqrt(largest / smallest eigenvalue)
Components shorter than L_MIN or rounder than E_MIN are removed.

Honest selection: (L_MIN, E_MIN) is chosen on the Garlock VALIDATION blocks only
(the v5 block split reproduced exactly, as in eval_garlock_test.py). Garlock test and
Utah C are then scored once with that choice. The full grid on the test areas is
printed for information and must not be used to choose.

Usage (server, <work dir>/utah, fault_env), one experiment folder at a time:
    python shape_filter.py exp_mix512_s42
Reads <exp>/test_results.json (best_threshold), <exp>/garlock_prob.tif, <exp>/utahC_prob.tif.
"""
import json
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from shapely.geometry import Point, box
from scipy import ndimage as ndi
from scipy.ndimage import maximum_filter

GDIR = Path("../garlock_ground")
V5 = Path("../patches_wgf_v5")
UTAH_DTM, UTAH_GPKG = "pilot_c/output_be.tif", "utah_ri280_10k.gpkg"
PX = 0.5
L_GRID = [0, 10, 20, 30, 50, 75, 100]          # metres
E_GRID = [1.0, 1.5, 2.0, 3.0, 4.0]
CH = ["hillshade.tif", "slope.tif", "aspect_sin.tif", "aspect_cos.tif", "roughness.tif"]
BUFFER_M = 2.5
PATCH, STRIDE, MIN_VALID_FRAC, BLOCK_PATCHES = 256, 128, 0.95, 8
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED, SAMPLE_ROWS = 42, 200

exp = Path(sys.argv[1])
T = round(json.load(open(exp / "test_results.json"))["best_threshold"], 2)
print(f"{exp}: threshold {T} (from training, chosen on Garlock val)")


def dil(a, r):
    return maximum_filter(a.astype(np.uint8), size=2 * r + 1) > 0


def burn(geoms, shape, transform):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, bool)
    return rasterize(((g, 1) for g in geoms), out_shape=shape, transform=transform, dtype="uint8").astype(bool)


def component_shapes(pred):
    """label map, length (m) and elongation per component, from second moments."""
    lab, n = ndi.label(pred, structure=np.ones((3, 3)))
    if n == 0:
        return lab, np.zeros(1), np.zeros(1)
    yy, xx = np.indices(pred.shape, dtype=np.float32)
    idx = np.arange(1, n + 1)
    one = np.ones(pred.shape, np.float32)
    cnt = ndi.sum(one, lab, idx)
    my, mx = ndi.sum(yy, lab, idx) / cnt, ndi.sum(xx, lab, idx) / cnt
    syy = ndi.sum(yy * yy, lab, idx) / cnt - my ** 2 + 1 / 12
    sxx = ndi.sum(xx * xx, lab, idx) / cnt - mx ** 2 + 1 / 12
    sxy = ndi.sum(xx * yy, lab, idx) / cnt - mx * my
    tr_, det = syy + sxx, syy * sxx - sxy ** 2
    disc = np.sqrt(np.maximum(tr_ ** 2 / 4 - det, 0))
    l1, l2 = tr_ / 2 + disc, np.maximum(tr_ / 2 - disc, 1e-6)
    length = np.concatenate([[0], np.sqrt(12 * l1) * PX])   # exact for a straight segment
    elong = np.concatenate([[0], np.sqrt(l1 / l2)])
    return lab, length, elong


def filtered(lab, length, elong, L, E):
    keep = (length >= L) & (elong >= E)
    keep[0] = False
    return keep[lab]


# ======================= Garlock: reproduce v5 block split =======================
rng = np.random.default_rng(SEED)
srcs = [rasterio.open(GDIR / f) for f in CH]
for s in srcs:
    rng.choice(s.height, size=min(SAMPLE_ROWS, s.height), replace=False)
ref = srcs[0]
H, W, tr = ref.height, ref.width, ref.transform
ys = list(range(0, H - PATCH + 1, STRIDE)); xs = list(range(0, W - PATCH + 1, STRIDE))
n_by = (H // STRIDE) // BLOCK_PATCHES + 2; n_bx = (W // STRIDE) // BLOCK_PATCHES + 2
block_ids = [(by, bx) for by in range(n_by) for bx in range(n_bx)]
rng.shuffle(block_ids)
n = len(block_ids); n_train = int(n * SPLIT["train"]); n_val = int(n * SPLIT["val"])
block_split = {b: ("train" if k < n_train else "val" if k < n_train + n_val else "test")
               for k, b in enumerate(block_ids)}
blk = lambda i: i // BLOCK_PATCHES
aoi = gpd.read_file(GDIR / "aoi.gpkg").union_all() if (GDIR / "aoi.gpkg").exists() else None

full_valid = np.ones((H, W), bool)
for s in srcs:
    a = s.read(1).astype(np.float32)
    v = np.isfinite(a)
    if s.nodata is not None:
        v &= a != s.nodata
    full_valid &= v
del a, v


def windows(split):
    out = []
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            c = {block_split[(blk(yi), blk(xi))], block_split[(blk(yi + 1), blk(xi))],
                 block_split[(blk(yi), blk(xi + 1))], block_split[(blk(yi + 1), blk(xi + 1))]}
            if c != {split}:
                continue
            if aoi is not None:
                cx, cy = rasterio.transform.xy(ref.window_transform(Window(x, y, PATCH, PATCH)), PATCH // 2, PATCH // 2)
                if not aoi.contains(Point(cx, cy)):
                    continue
            if full_valid[y:y + PATCH, x:x + PATCH].mean() < MIN_VALID_FRAC:
                continue
            out.append((y, x))
    return out


regions = {}
for split in ("val", "test"):
    w = windows(split)
    npz = V5 / f"{split}.npz"
    if npz.exists() and "mask_certain" in np.load(npz).files:
        n_npz = len(np.load(npz)["mask_certain"])
        print(f"Garlock {split} windows reproduced {len(w)} | {npz.name} {n_npz}")
        assert len(w) == n_npz, f"{split} split NOT reproduced"
    m = np.zeros((H, W), bool)
    for y, x in w:
        m[y:y + PATCH, x:x + PATCH] = True
    regions[split] = m & full_valid

g = gpd.read_file(GDIR / "WGF_faults_only.gpkg", layer="faults")
if g.crs.to_epsg() != ref.crs.to_epsg():
    g = g.to_crs(epsg=ref.crs.to_epsg())
gt_all = burn(list(g.geometry.buffer(BUFFER_M)), (H, W), tr)
gd = {r: dil(gt_all, r) for r in (3, 10, 20)}

with rasterio.open(exp / "garlock_prob.tif") as r:
    assert (r.height, r.width) == (H, W), "Garlock prob grid differs"
    gprob = r.read(1).astype(np.float32)
g_lab, g_len, g_el = component_shapes((gprob > T) & full_valid)
print(f"Garlock components at t={T}: {len(g_len) - 1}")


def score_g(pred, split, r=3):
    ev = regions[split]
    p_ = pred & ev
    gt = gt_all & ev
    P = (p_ & gd[r]).sum() / max(p_.sum(), 1)
    R = (gt & dil(p_, r)).sum() / max(gt.sum(), 1)
    return P, R, 2 * P * R / (P + R + 1e-8)


# ======================= Utah C =======================
with rasterio.open(exp / "utahC_prob.tif") as r:
    uprob = r.read(1).astype(np.float32); utr, ush, ucrs = r.transform, (r.height, r.width), r.crs
with rasterio.open(UTAH_DTM) as r:
    zm = r.read(1, masked=True)
uvalid = ~np.ma.getmaskarray(zm) & np.isfinite(zm.filled(np.nan))
ug = gpd.read_file(UTAH_GPKG)
if ucrs.to_epsg() and ug.crs.to_epsg() and ucrs.to_epsg() != ug.crs.to_epsg():
    ug = ug.to_crs(ucrs)
ug = ug[ug.intersects(box(utr.c, utr.f + utr.e * ush[0], utr.c + utr.a * ush[1], utr.f))]
well, other = ug[ug.MappingConstraint == "Well Constrained"], ug[ug.MappingConstraint != "Well Constrained"]
u_gt = burn(list(well.geometry.buffer(BUFFER_M)), ush, utr) & uvalid
u_ign = burn(list(other.geometry.buffer(10.0)), ush, utr) & ~u_gt
u_ev = uvalid & ~u_ign
ugd = {r: dil(u_gt, r) for r in (3, 10, 20)}
u_lab, u_len, u_el = component_shapes((uprob > T) & uvalid)
print(f"Utah C components at t={T}: {len(u_len) - 1}")


def score_u(pred, r=3):
    p_ = pred & u_ev
    P = (p_ & ugd[r]).sum() / max(p_.sum(), 1)
    R = (u_gt & dil(p_, r)).sum() / max(u_gt.sum(), 1)
    return P, R, 2 * P * R / (P + R + 1e-8)


# ======================= grid =======================
rows = []
for L in L_GRID:
    for E in E_GRID:
        gp = filtered(g_lab, g_len, g_el, L, E)
        up = filtered(u_lab, u_len, u_el, L, E)
        rows.append({"L": L, "E": E, "g_val": score_g(gp, "val"), "g_test": score_g(gp, "test"),
                     "u": score_u(up), "u_area": float((up & u_ev).sum() / u_ev.sum())})
base = next(r for r in rows if r["L"] == 0 and r["E"] == 1.0)
best = max(rows, key=lambda r: r["g_val"][2])

print("\nfull grid, bF1 at 1.5 m (choose ONLY by the Garlock val column)")
print(f"{'L m':>5s} {'E':>4s} | {'G val':>6s} | {'G test':>6s} {'bP':>5s} {'bR':>5s} | {'Utah':>6s} {'bP':>5s} {'bR':>5s} {'area':>6s}")
for r in rows:
    mark = "  <- chosen on Garlock val" if r is best else ("  (no filter)" if r is base else "")
    print(f"{r['L']:5d} {r['E']:4.1f} | {r['g_val'][2]:.3f}  | {r['g_test'][2]:.3f}  {r['g_test'][0]:.3f} {r['g_test'][1]:.3f} | "
          f"{r['u'][2]:.3f}  {r['u'][0]:.3f} {r['u'][1]:.3f} {100*r['u_area']:5.2f}%{mark}")

print(f"\nresult (L {best['L']} m, E {best['E']} chosen on Garlock val):")
for name, f in (("no filter", base), ("shape filter", best)):
    gp = filtered(g_lab, g_len, g_el, f["L"], f["E"]); up = filtered(u_lab, u_len, u_el, f["L"], f["E"])
    gs = " ".join(f"{r*PX:.1f}m {score_g(gp, 'test', r)[2]:.3f}" for r in (3, 10, 20))
    us = " ".join(f"{r*PX:.1f}m {score_u(up, r)[2]:.3f}" for r in (3, 10, 20))
    print(f"  {name:12s} Garlock test bF1 {gs} | Utah C bF1 {us}")

with open(exp / "shape_filter.json", "w") as fh:
    json.dump({"threshold": T, "chosen": {"L": best["L"], "E": best["E"]},
               "grid": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows]},
              fh, indent=2, default=float)
print(f"saved {exp}/shape_filter.json")
