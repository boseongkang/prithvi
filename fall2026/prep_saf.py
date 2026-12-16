"""Prepare the expert mapped San Andreas block (unpublished mapping, not distributed) for evaluation and false
positive review. The block is mapped completely, so inside it a prediction far from every
line can be treated as a false positive without a geologist. Nothing from this area was used for training.

Writes into <saf dir>:
  dtm_box.tif      dem_05.tif with every pixel outside the trapezoid set to nodata (the scorer's region mask)
  saf_eval.gpkg    the mapped lines in the DTM's CRS with eval = pos for every line (one fault class), plus the
                   original fault_cls and geomorph columns
Usage (server, <work dir>/utah, fault_env):  python prep_saf.py ../saf
Needs: ../saf/dem_05.tif, SAF_aoi.gpkg, SAF_faults_certain.gpkg (private inputs).
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window

d = Path(sys.argv[1])
with rasterio.open(d / "dem_05.tif") as r:
    crs = r.crs
aoi = gpd.read_file(d / "SAF_aoi.gpkg").to_crs(crs)
f = gpd.read_file(d / "SAF_faults_certain.gpkg").to_crs(crs)
f["eval"] = "pos"
f.to_file(d / "saf_eval.gpkg", layer="faults", driver="GPKG")
inside = f.intersection(aoi.union_all()).length.sum() / 1000
print(f"lines {len(f)}, {f.length.sum() / 1000:.2f} km, inside the trapezoid {inside:.2f} km -> {d / 'saf_eval.gpkg'}")

with rasterio.open(d / "dem_05.tif") as r:
    prof = r.profile.copy()
    prof.update(driver="GTiff", dtype="float32", nodata=-9999.0, compress="lzw", tiled=True,
                blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    geoms = list(aoi.geometry)
    n_in = n_valid = 0
    with rasterio.open(d / "dtm_box.tif", "w", **prof) as dst:
        for r0 in range(0, r.height, 2000):
            win = Window(0, r0, r.width, min(2000, r.height - r0))
            z = r.read(1, window=win, masked=True)
            outside = geometry_mask(geoms, out_shape=(win.height, win.width), transform=r.window_transform(win))
            bad = np.ma.getmaskarray(z) | ~np.isfinite(z.filled(np.nan)) | outside
            dst.write(np.where(bad, -9999.0, z.filled(-9999.0)).astype(np.float32), 1, window=win)
            n_in += int((~outside).sum()); n_valid += int((~bad).sum())
px = abs(prof["transform"].a * prof["transform"].e)
print(f"trapezoid {n_in * px / 1e6:.2f} km2, with lidar {n_valid * px / 1e6:.2f} km2 -> {d / 'dtm_box.tif'}")
