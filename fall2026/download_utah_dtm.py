"""Download the UGRC 2013-2014 Wasatch Front 0.5 m DTM tiles that touch the RI-280 corridor,
then mosaic them into one GeoTIFF per request tile of utah_sections.py.

Tile URL: https://storage.googleapis.com/state-of-utah-sgid-downloads/lidar/wasatch-front-2013-2014/DTMs/bh<USNG>.zip
(USNG from WasatchFront_LiDAR_2013_2014_2000m_DEMs_Index.shp, 2 km tiles).

Steps (run from <work dir>/utah, fault_env):
    python download_utah_dtm.py plan          # counts only, nothing downloaded
    python download_utah_dtm.py download      # zips into ugrc/zips (resumes, skips finished files)
    python download_utah_dtm.py mosaic        # ugrc/mosaic/<section>_<k>.tif, one per corridor tile
Needs utah_corridor.gpkg and utah_tiles.csv from utah_sections.py.
"""
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import requests

BASE = "https://storage.googleapis.com/state-of-utah-sgid-downloads/lidar/wasatch-front-2013-2014/DTMs/bh{}.zip"
INDEX = Path("ugrc/WasatchFront_LiDAR_2013_2014_2000m_DEMs_Index.shp")
ZIPS, UNZ, MOS = Path("ugrc/zips"), Path("ugrc/tiles"), Path("ugrc/mosaic")
WORKERS = 4

mode = sys.argv[1] if len(sys.argv) > 1 else "plan"
idx = gpd.read_file(INDEX)
cor = gpd.read_file("utah_corridor.gpkg").to_crs(idx.crs)
hit = gpd.sjoin(idx, cor[["SectionName", "geometry"]], predicate="intersects")
names = sorted(hit["USNG"].unique())
print(f"index {len(idx)} tiles, {len(names)} touch the corridor "
      f"(about {len(names) * 63 / 1000:.0f} GB of zips at ~63 MB each, UGRC figure)")
print(hit.groupby("SectionName")["USNG"].nunique().sort_values(ascending=False).to_string())


def url_ok(name):
    for n in (name, name[:2] + {"S": "T", "T": "S"}.get(name[2], name[2]) + name[3:]):
        u = BASE.format(n)
        if requests.head(u, timeout=30).status_code == 200:
            return n, u
    return name, None


def fetch(name):
    out = ZIPS / f"{name}.zip"
    if out.exists():
        try:
            with zipfile.ZipFile(out) as z:
                if z.testzip() is None:
                    return name, "have"
        except zipfile.BadZipFile:
            pass
    n, u = url_ok(name)
    if u is None:
        return name, "missing"
    tmp = out.with_suffix(".part")
    with requests.get(u, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(out)
    return name, "ok" if n == name else f"ok as {n}"


if mode == "plan":
    print("\nfirst 3 URLs:", *[BASE.format(n) for n in names[:3]], sep="\n  ")
    for n in names[:3]:
        print(n, "->", url_ok(n)[1] or "NOT FOUND")

elif mode == "download":
    ZIPS.mkdir(parents=True, exist_ok=True)
    stat = {}
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, (n, s) in enumerate(ex.map(fetch, names), 1):
            stat[s.split()[0]] = stat.get(s.split()[0], 0) + 1
            if s not in ("ok", "have") or i % 25 == 0:
                print(f"{i}/{len(names)} {n} {s}", flush=True)
    print("done:", stat)
    miss = [n for n in names if not (ZIPS / f"{n}.zip").exists()]
    pd.Series(miss, dtype=str).to_csv("ugrc/missing_tiles.csv", index=False)
    print(f"missing {len(miss)} (listed in ugrc/missing_tiles.csv)")

elif mode == "mosaic":
    import rasterio
    from rasterio.merge import merge
    UNZ.mkdir(parents=True, exist_ok=True); MOS.mkdir(parents=True, exist_ok=True)
    for z in sorted(ZIPS.glob("*.zip")):
        d = UNZ / z.stem
        if not d.exists():
            with zipfile.ZipFile(z) as zz:
                zz.extractall(d)
    rasters = {}
    for p in UNZ.rglob("*"):
        if p.suffix.lower() in (".img", ".tif", ".tiff"):
            rasters.setdefault(p.parent.relative_to(UNZ).parts[0], p)
    print(f"{len(rasters)} unzipped tiles with a raster")
    req = pd.read_csv("utah_tiles.csv")
    req["k"] = req.groupby("section").cumcount()
    tile_geo = idx.set_index("USNG")
    for _, t in req.iterrows():
        out = MOS / f"{t.section.replace(' ', '_')}_{t.k:02d}.tif"
        if out.exists():
            continue
        from shapely.geometry import box
        b = gpd.GeoSeries([box(t.xmin, t.ymin, t.xmax, t.ymax)], crs="EPSG:26912").to_crs(idx.crs).iloc[0]
        use = [rasters[n] for n in tile_geo.index[tile_geo.intersects(b)] if n in rasters]
        if not use:
            print(f"{out.name}: no tiles"); continue
        srcs = [rasterio.open(p) for p in use]
        arr, tr = merge(srcs, bounds=b.bounds, nodata=-9999.0)
        prof = srcs[0].profile.copy()
        prof.update(driver="GTiff", height=arr.shape[1], width=arr.shape[2], transform=tr, count=1,
                    dtype="float32", nodata=-9999.0, compress="lzw", tiled=True, BIGTIFF="IF_SAFER")
        with rasterio.open(out, "w", **prof) as dst:
            dst.write(arr[0].astype(np.float32), 1)
        for s in srcs:
            s.close()
        print(f"{out.name}: {len(use)} tiles, {arr.shape[2]}x{arr.shape[1]} px", flush=True)
