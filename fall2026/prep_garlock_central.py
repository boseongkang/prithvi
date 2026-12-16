"""Prepare the central Garlock block (unpublished expert mapping, EarthScope 0.5 m DTM) for evaluation.
This block was never used for training.

Writes into <GC dir>:
  dtm_box.tif                 output_be.tif with every pixel outside the mapped box set to nodata. The mapping is
                              complete only inside the box, so the predicted area budget, the background and the
                              scored line length are all counted inside the box only.
  garlock_central_eval.gpkg   one layer of fault lines with two columns:
      eval      pos = certain or certain but approximate of any age (scored and trained as faults);
                weak = probable or possible (excluded from the loss, never scored as positives)
      eval_age  hol_pos, pleist_pos, norec_pos, hol_weak, pleist_weak: the same split by Recency, for the
                Holocene versus Pleistocene comparison
Usage (server, <work dir>/utah, fault_env):  python prep_garlock_central.py ../garlock_central
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window

gc = Path(sys.argv[1])
src = gc / "garlock_central_expert.gpkg"
box = gpd.read_file(src, layer="box")
f = gpd.read_file(src, layer="faults")

rec, cer = f["Recency"].fillna(""), f["certainty"].fillna("")
sure = cer.isin(["certain", "certain but approximate"])
# eval: age agnostic fault class (decision of 2026-10-14: one fault class, Holocene and Pleistocene together)
#   pos   certain + certain but approximate, any Recency (the scored positives and the training positives)
#   weak  probable + possible (left out of the loss, not scored as positives)
f["eval"] = np.where(sure, "pos", "weak")
# eval_age: the same lines split by Recency, for the Holocene versus Pleistocene comparison only
age = np.select([rec == "Holocene", rec == "Pleistocene"], ["hol", "pleist"], "norec")
f["eval_age"] = np.char.add(np.char.add(age.astype(str), "_"), np.where(sure, "pos", "weak"))
out_g = gc / "garlock_central_eval.gpkg"
f.to_file(out_g, layer="faults", driver="GPKG")
inside = f.intersection(box.to_crs(f.crs).union_all()).length / 1000
print("km inside the box: eval (age agnostic) and eval_age")
print(inside.groupby(f["eval"]).sum().round(2).to_string())
print(inside.groupby(f["eval_age"]).sum().round(2).to_string())

with rasterio.open(gc / "output_be.tif") as r:
    prof = r.profile.copy()
    prof.update(driver="GTiff", dtype="float32", nodata=-9999.0, compress="lzw", tiled=True,
                blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    geoms = list(box.to_crs(r.crs).geometry)
    n_in = n_valid = 0
    with rasterio.open(gc / "dtm_box.tif", "w", **prof) as dst:
        for r0 in range(0, r.height, 2000):
            win = Window(0, r0, r.width, min(2000, r.height - r0))
            z = r.read(1, window=win, masked=True)
            outside = geometry_mask(geoms, out_shape=(win.height, win.width),
                                    transform=r.window_transform(win))          # True outside the box
            bad = np.ma.getmaskarray(z) | ~np.isfinite(z.filled(np.nan)) | outside
            dst.write(np.where(bad, -9999.0, z.filled(-9999.0)).astype(np.float32), 1, window=win)
            n_in += int((~outside).sum()); n_valid += int((~bad).sum())
px = abs(prof["transform"].a * prof["transform"].e)
print(f"box {n_in * px / 1e6:.2f} km2, with lidar {n_valid * px / 1e6:.2f} km2 -> {gc / 'dtm_box.tif'}")
