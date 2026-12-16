"""Fast area matched detection share per LINE CLASS (same numbers as area_match.py + fn_audit.py, without the
background sampling, relief filters and cards that make fn_audit slow): one threshold per experiment at AREA %
predicted area over the valid pixels of DTM, then for every class of FIELD the share of line pixels with a
prediction within NEAR_M. Lines outside the valid part of DTM (nodata, e.g. outside the mapped box or inside the
training half) are not scored, so DTM selects the evaluation region.

Usage (server, <work dir>/utah, fault_env; nice keeps it from slowing a training run):
    nice -n 19 python gc_class_recall.py exp_wide512a_s42 exp_wide512ca4k_s42
Env: DTM (../garlock_central/dtm_box.tif), GPKG (../garlock_central/garlock_central_eval.gpkg), FIELD (eval),
     CLASSES (pos,pleist_certain,hol_weak,pleist_weak), AREA (2), PROB (gc_prob.tif; comma list = several maps per experiment), NEAR_M (10), OUT (gc_class_recall.txt)
     CORR_M (10,25; "" = off): also correctness = share of predicted pixels within that distance of ANY line of the
     GPKG (every class, since a prediction on a mapped line of another class is not a false alarm), and
     quality = 1 / (1/completeness + 1/correctness - 1) (Wiedemann et al. 1998) with the completeness of the first
     class at the same distance. Appended to the same line, so the earlier parsers (b1_extra.sh, queues) still match.
"""
import os
import sys
import time

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import label, maximum_filter
from shapely.geometry import box

DTM = os.environ.get("DTM", "../garlock_central/dtm_box.tif")
GPKG = os.environ.get("GPKG", "../garlock_central/garlock_central_eval.gpkg")
FIELD = os.environ.get("FIELD", "eval")
# CLASSES: comma list of values of FIELD, or "field:value" entries to read another column (default below: the age
# agnostic positives first, then the Recency split of prep_garlock_central.py)
CLASSES = [c.strip() for c in os.environ.get("CLASSES", "eval:pos,eval_age:hol_pos,eval_age:pleist_pos,eval_age:hol_weak,eval_age:pleist_weak").split(",")]
AREA = float(os.environ.get("AREA", "2"))
PROBS = [x.strip() for x in os.environ.get("PROB", "gc_prob.tif").split(",") if x.strip()]   # several maps per experiment: comma list
NEAR_M = float(os.environ.get("NEAR_M", "10"))
OUT = os.environ.get("OUT", "gc_class_recall.txt")
CORR_M = [float(x) for x in os.environ.get("CORR_M", "10,25").split(",") if x.strip()]
PX = 0.5

t0 = time.time()
with rasterio.open(DTM) as r:
    z = r.read(1, masked=True)
    tr, shape, crs = r.transform, (r.height, r.width), r.crs
valid = ~np.ma.getmaskarray(z) & np.isfinite(z.filled(np.nan))
del z
g = gpd.read_file(GPKG)
if crs.to_epsg() and g.crs.to_epsg() and crs.to_epsg() != g.crs.to_epsg():
    g = g.to_crs(crs)
g = g[g.intersects(box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f))].reset_index(drop=True)
lines = {}
for spec in list(CLASSES):
    fld, c = spec.split(":", 1) if ":" in spec else (FIELD, spec)
    if fld not in g.columns:
        print(f"{GPKG}: column {fld} missing (re-run prep_garlock_central.py), {spec} skipped"); CLASSES.remove(spec); continue
    sub = g[g[fld].astype(str) == c]
    m = rasterize(((geom, 1) for geom in sub.geometry), out_shape=shape, transform=tr, dtype="uint8") > 0 if len(sub) else np.zeros(shape, bool)
    lines[spec] = m & valid
any_line = (rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=tr, dtype="uint8") > 0) & valid if len(g) else np.zeros(shape, bool)
near_any = {m: maximum_filter(any_line.astype(np.uint8), size=2 * int(m / PX) + 1) > 0 for m in CORR_M}
print(f"{DTM}: {int(valid.sum())} valid px | " + " | ".join(f"{c.split(':', 1)[-1]} {lines[c].sum() * PX / 1000:.2f} km" for c in CLASSES)
      + f" | {time.time() - t0:.0f}s", flush=True)
r_near = int(NEAR_M / PX)


def fill_ties(pred, p, t, valid, need):
    """Fill the budget from the pixels tied at the threshold by growing the predicted set into the tied pixels that
    touch it (the same as a slightly lower threshold), in raster order when more touch than are needed, and from the
    remaining tied pixels in raster order when the growth stalls. Until
    2026-10-19 the fill was a seeded random subset of the tied pixels; that is a scatter, and a scatter of 0.2% of
    the area alone puts a predicted pixel within 10 m of most line pixels, so maps with a plateau at the threshold
    (3.5e5 tied pixels were seen on altered inputs) had their completeness inflated. Returns (tied pixels, tied
    blobs, pixels used, budget left unfilled after 100 growth steps)."""
    tie = (p == t) & valid
    n_tie = int(tie.sum())
    n_blob = int(label(tie)[1])
    used = 0
    for _ in range(100):
        if need <= 0:
            break
        rim = (maximum_filter(pred.astype(np.uint8), size=3) > 0) & tie
        idx = np.flatnonzero(rim)
        if len(idx) == 0:
            break
        if len(idx) > need:
            idx = idx[:need]
        pred.ravel()[idx] = True
        tie.ravel()[idx] = False
        need -= len(idx); used += len(idx)
    if need > 0:                                   # tied pixels that touch nothing predicted: take them in raster order
        idx = np.flatnonzero(tie)[:need]           # (a compact strip, still not a scatter); enough always exist
        pred.ravel()[idx] = True
        need -= len(idx); used += len(idx)
    return n_tie, n_blob, used, max(need, 0)


for exp, PROB in ((e, pr) for e in sys.argv[1:] for pr in PROBS):
    path = os.path.join(exp, PROB)
    if not os.path.exists(path):
        print(f"{exp}: {PROB} missing, skipped", flush=True); continue
    with rasterio.open(path) as r:
        assert (r.height, r.width) == shape, f"{path}: grid differs from {DTM}"
        p = r.read(1).astype(np.float32)
    # exactly AREA % of the valid pixels: the k-th largest probability is the threshold; pixels strictly above it are
    # taken, and if many pixels share that value (plateaus in the probability map) the budget is filled by growing
    # into the tied pixels that touch the predicted set (fill_ties). area_match.py rounds the quantile to 3 decimals
    # instead, which let the predicted area drift (2.34% was seen on the central Garlock box).
    pv = p[valid]
    k = int(round(len(pv) * AREA / 100))
    t = float(np.partition(pv, len(pv) - k)[len(pv) - k])
    del pv
    pred = (p > t) & valid
    need = k - int(pred.sum())
    n_tie, n_blob, used, short = 0, 0, 0, 0
    if need > 0:
        n_tie, n_blob, used, short = fill_ties(pred, p, t, valid, need)
    area = 100 * float(pred.sum() / valid.sum())
    del p
    detected = maximum_filter(pred.astype(np.uint8), size=2 * r_near + 1) > 0     # same as fn_audit.py
    parts = []
    for c in CLASSES:
        n = int(lines[c].sum()); lab = c.split(":", 1)[-1]
        parts.append(f"{lab} {100 * detected[lines[c]].mean():.1f}%" if n else f"{lab} n/a")
    tie_note = (f" (ties {n_tie} in {n_blob} blobs, used {used}" + (f", short {short}" if short else "") + ")") if n_tie else ""
    line = (f"{exp:22s} {PROB} T {t:.4f} | area {area:.2f}%{tie_note}"
            + f" | within {NEAR_M:.0f} m: " + " | ".join(parts))
    if CORR_M and CLASSES and lines[CLASSES[0]].sum():
        cq = []
        for m in CORR_M:
            corr = float(near_any[m][pred].mean())
            comp = float((maximum_filter(pred.astype(np.uint8), size=2 * int(m / PX) + 1) > 0)[lines[CLASSES[0]]].mean())
            qual = comp * corr / max(comp + corr - comp * corr, 1e-9)
            cq.append(f"corr{m:.0f} {100 * corr:.1f}% qual{m:.0f} {100 * qual:.1f}%")
        line += " | " + " | ".join(cq)
    print(line + f" | {time.time() - t0:.0f}s", flush=True)
    with open(OUT, "a") as fh:
        fh.write(f"[{os.path.basename(DTM)} area {AREA:g}%] " + line + "\n")
