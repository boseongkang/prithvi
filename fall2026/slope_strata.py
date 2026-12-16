"""Slope stratified false positives (Track A, 2026-10-19): is the 2% prediction budget spent on steep ground?

For every experiment: the predicted set at exactly AREA % of the valid pixels (same rule as gc_class_recall.py),
false positives = predicted pixels farther than NEAR_M from ANY mapped line of the GPKG, then per slope bin
  area%      share of the valid pixels in the bin
  pred%      share of the predicted pixels in the bin
  FP%        share of the false positive pixels in the bin
  FP/area    enrichment (1 = false positives spread like the terrain; 3 = three times over represented)
  FPrate     false positive pixels / valid pixels of the bin (per mille)
  label%     share of the first class line pixels in the bin
  recall     share of those line pixels with a prediction within NEAR_M
A detector that fires on steep ground regardless of scarps shows FP/area rising with slope and recall roughly
flat; a scarp detector shows recall independent of the background slope and FP/area near 1.

Usage (server, <work dir>/utah, fault_env):
    nice -n 19 python slope_strata.py exp_ens_mix6 exp_b3two_s42                          # central Garlock box
    DTM=pilot_c/output_be.tif SLOPE=pilot_c/ch/slope.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint \\
        CLASSES="Well Constrained" PROB=utahC_prob.tif OUT=slope_strata_utahC.txt nice -n 19 python slope_strata.py exp_ens_mix6
Env: as gc_class_recall.py (DTM, GPKG, FIELD, CLASSES, AREA, PROB, NEAR_M, OUT) plus SLOPE (../garlock_central/ch/slope.tif)
     and BINS (0,5,10,20,30,90 degrees).
"""
import os
import sys

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import maximum_filter
from shapely.geometry import box

DTM = os.environ.get("DTM", "../garlock_central/dtm_box.tif")
SLOPE = os.environ.get("SLOPE", "../garlock_central/ch/slope.tif")
GPKG = os.environ.get("GPKG", "../garlock_central/garlock_central_eval.gpkg")
FIELD = os.environ.get("FIELD", "eval")
CLASSES = [c.strip() for c in os.environ.get("CLASSES", "eval:pos").split(",")]
AREA = float(os.environ.get("AREA", "2"))
PROB = os.environ.get("PROB", "gc_prob.tif")
NEAR_M = float(os.environ.get("NEAR_M", "10"))
OUT = os.environ.get("OUT", "slope_strata.txt")
BINS = [float(b) for b in os.environ.get("BINS", "0,5,10,20,30,90").split(",")]
PX = 0.5

with rasterio.open(DTM) as r:
    z = r.read(1, masked=True)
    tr, shape, crs = r.transform, (r.height, r.width), r.crs
valid = ~np.ma.getmaskarray(z) & np.isfinite(z.filled(np.nan))
del z
with rasterio.open(SLOPE) as r:
    assert (r.height, r.width) == shape, f"{SLOPE}: grid differs from {DTM}"
    sl = r.read(1).astype(np.float32)
    if r.nodata is not None:
        valid &= sl != r.nodata
valid &= np.isfinite(sl)
g = gpd.read_file(GPKG)
if crs.to_epsg() and g.crs.to_epsg() and crs.to_epsg() != g.crs.to_epsg():
    g = g.to_crs(crs)
g = g[g.intersects(box(tr.c, tr.f + tr.e * shape[0], tr.c + tr.a * shape[1], tr.f))].reset_index(drop=True)
fld, c = CLASSES[0].split(":", 1) if ":" in CLASSES[0] else (FIELD, CLASSES[0])
sub = g[g[fld].astype(str) == c]
lab = (rasterize(((geom, 1) for geom in sub.geometry), out_shape=shape, transform=tr, dtype="uint8") > 0) & valid if len(sub) else np.zeros(shape, bool)
any_line = (rasterize(((geom, 1) for geom in g.geometry), out_shape=shape, transform=tr, dtype="uint8") > 0) & valid if len(g) else np.zeros(shape, bool)
r_near = int(NEAR_M / PX)
near_any = maximum_filter(any_line.astype(np.uint8), size=2 * r_near + 1) > 0
bin_idx = np.digitize(sl, BINS[1:-1])                       # 0 .. len(BINS)-2
names = [f"{BINS[i]:g}-{BINS[i + 1]:g}" for i in range(len(BINS) - 1)]
area_cnt = np.bincount(bin_idx[valid], minlength=len(names)).astype(float)
lab_cnt = np.bincount(bin_idx[lab], minlength=len(names)).astype(float)
print(f"{DTM}: {int(valid.sum())} valid px, {c} {lab.sum() * PX / 1000:.2f} km, any line {any_line.sum() * PX / 1000:.2f} km | "
      f"slope bins (deg) {names}", flush=True)
hdr = ["terrain  " + " ".join(f"{n:>9s}" for n in names) + "   area%",
       "         " + " ".join(f"{100 * a / area_cnt.sum():8.1f}%" for a in area_cnt),
       "labels   " + " ".join(f"{100 * a / max(lab_cnt.sum(), 1):8.1f}%" for a in lab_cnt) + "   label%  (share of the line pixels per bin)"]
print("\n".join(hdr))
with open(OUT, "a") as fh:
    fh.write(f"[{os.path.basename(DTM)} area {AREA:g}%] bins {names}\n" + "\n".join("  " + h for h in hdr) + "\n")
for exp in sys.argv[1:]:
    path = os.path.join(exp, PROB)
    if not os.path.exists(path):
        print(f"{exp}: {PROB} missing, skipped", flush=True); continue
    with rasterio.open(path) as r:
        assert (r.height, r.width) == shape, f"{path}: grid differs from {DTM}"
        p = r.read(1).astype(np.float32)
    pv = p[valid]
    k = int(round(len(pv) * AREA / 100))
    t = float(np.partition(pv, len(pv) - k)[len(pv) - k])
    del pv
    pred = (p > t) & valid
    need = k - int(pred.sum())
    if need > 0:                                   # same deterministic rim fill as gc_class_recall.py (no random scatter)
        tie = (p == t) & valid
        for _ in range(100):
            if need <= 0:
                break
            idx = np.flatnonzero((maximum_filter(pred.astype(np.uint8), size=3) > 0) & tie)
            if len(idx) == 0:
                break
            idx = idx[:need]
            pred.ravel()[idx] = True; tie.ravel()[idx] = False; need -= len(idx)
        if need > 0:
            idx = np.flatnonzero(tie)[:need]; pred.ravel()[idx] = True; need -= len(idx)
    del p
    fp = pred & ~near_any
    det = maximum_filter(pred.astype(np.uint8), size=2 * r_near + 1) > 0
    pred_cnt = np.bincount(bin_idx[pred], minlength=len(names)).astype(float)
    fp_cnt = np.bincount(bin_idx[fp], minlength=len(names)).astype(float)
    hit_cnt = np.bincount(bin_idx[lab & det], minlength=len(names)).astype(float)
    rows = [("pred%", [100 * a / pred_cnt.sum() for a in pred_cnt]),
            ("FP%", [100 * a / max(fp_cnt.sum(), 1) for a in fp_cnt]),
            ("FP/area", [(a / max(fp_cnt.sum(), 1)) / (b / area_cnt.sum()) if b else float("nan") for a, b in zip(fp_cnt, area_cnt)]),
            ("FPrate", [1000 * a / b if b else float("nan") for a, b in zip(fp_cnt, area_cnt)]),
            ("recall", [100 * h / l if l else float("nan") for h, l in zip(hit_cnt, lab_cnt)])]
    head = (f"{exp} {PROB} T {t:.4f} area {100 * pred.sum() / valid.sum():.2f}% | FP (> {NEAR_M:.0f} m from any line) "
            f"{100 * fp.sum() / pred.sum():.1f}% of the predicted pixels | {c} recall {100 * hit_cnt.sum() / max(lab_cnt.sum(), 1):.1f}%")
    print(head, flush=True)
    with open(OUT, "a") as fh:
        fh.write(f"[{os.path.basename(DTM)} area {AREA:g}%] {head}\n")
        for name, vals in rows:
            unit = {"FP/area": "x", "FPrate": "/1000"}.get(name, "%")
            line = f"  {name:8s}" + " ".join(f"{v:8.2f}{unit}" for v in vals)
            print(line); fh.write(line + "\n")
