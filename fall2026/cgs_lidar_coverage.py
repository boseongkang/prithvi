"""Where do "Accurately Located" CGS fault traces have high resolution lidar?

1. Takes Accurately Located traces from cgs_ap_traces.gpkg (EPSG:3310).
2. Builds a 1 km corridor around them and cuts it into 10 km grid cells.
3. Asks the OpenTopography catalog (otCatalog, no API key) which lidar point cloud
   datasets cover each cell (OpenTopography hosted only, plus 3DEP if FEDERATED=1).
4. Flags cells that overlap our existing training or test rasters (leakage guard).

Usage (server, <work dir>/california, fault_env):
    python cgs_lidar_coverage.py
Env:
    EXCLUDE   comma separated rasters or folders whose bounds must not be reused
              (default: ../garlock_ground)
    FEDERATED 1 = also list USGS 3DEP datasets (default 0)
Outputs: cgs_cells.gpkg (cells with dataset lists), cgs_cells.csv, cgs_ot_raw/ (raw replies),
         cgs_coverage_summary.txt
"""
import json
import os
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from shapely.geometry import box

CELL = 10_000.0          # m
BUF = 1_000.0            # m corridor half width
FED = os.environ.get("FEDERATED", "0") == "1"
EXCL = [p for p in os.environ.get("EXCLUDE", "../garlock_ground").split(",") if p]
API = "https://portal.opentopography.org/API/otCatalog"
HEAD = {"User-Agent": "fault-research-sjsu/1.0"}
RAW = Path("cgs_ot_raw"); RAW.mkdir(exist_ok=True)

tr = gpd.read_file("cgs_ap_traces.gpkg")
acc = tr[tr.LINE_TYPE.fillna("").str.strip().str.lower() == "accurately located"].copy()
print(f"Accurately Located: {len(acc)} features, {acc.length.sum() / 1000:.0f} km")

# leakage guard: bounds of every raster we already use
excl_geoms = []
for p in EXCL:
    p = Path(p)
    files = sorted(p.rglob("*.tif")) if p.is_dir() else [p]
    for f in files:
        try:
            with rasterio.open(f) as r:
                g = gpd.GeoSeries([box(*r.bounds)], crs=r.crs).to_crs(3310).iloc[0]
                excl_geoms.append(g)
        except Exception as e:
            print(f"skip {f}: {e}")
excl = gpd.GeoSeries(excl_geoms, crs=3310).union_all() if excl_geoms else None
print(f"exclusion rasters: {len(excl_geoms)}")

# corridor cells
corr = acc.buffer(BUF).union_all()
x0, y0, x1, y1 = corr.bounds
cells = []
for x in np.arange(np.floor(x0 / CELL) * CELL, x1, CELL):
    for y in np.arange(np.floor(y0 / CELL) * CELL, y1, CELL):
        c = box(x, y, x + CELL, y + CELL)
        if c.intersects(corr):
            cells.append(c)
cg = gpd.GeoDataFrame(geometry=cells, crs=3310)
cg["cell_id"] = [f"c{int(g.bounds[0] / 1000)}_{int(g.bounds[1] / 1000)}" for g in cg.geometry]
cg["corr_km2"] = cg.geometry.intersection(corr).area / 1e6
clipped = gpd.clip(acc[["FAULT_ZONE", "geometry"]], cg.geometry.union_all())
j = gpd.sjoin(clipped, cg[["cell_id", "geometry"]], predicate="intersects")
cell_geom = dict(zip(cg.cell_id, cg.geometry))
j["km"] = [g.intersection(cell_geom[cid]).length / 1000 for g, cid in zip(j.geometry, j.cell_id)]
agg = j.groupby("cell_id").agg(acc_km=("km", "sum"),
                               zones=("FAULT_ZONE", lambda s: ";".join(sorted(set(map(str, s))))))
cg = cg.merge(agg, on="cell_id", how="left")
cg["overlaps_existing"] = cg.geometry.intersects(excl) if excl is not None else False
print(f"cells: {len(cg)}")


def names_from(js):
    """Collect dataset names from the catalog reply (structure not fixed, so walk it)."""
    out = []

    def walk(o):
        if isinstance(o, dict):
            if "Dataset" in o and isinstance(o["Dataset"], dict):
                d = o["Dataset"]
                nm = d.get("alternateName") or d.get("name")
                if nm:
                    out.append(str(nm))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(js)
    return sorted(set(out))


wgs = cg.to_crs(4326)
found = []
for i, (cid, g) in enumerate(zip(cg.cell_id, wgs.geometry)):
    f = RAW / f"{cid}.json"
    if f.exists():
        js = json.loads(f.read_text())
    else:
        a, b, c, d = g.bounds
        params = {"productFormat": "PointCloud", "minx": a, "miny": b, "maxx": c, "maxy": d,
                  "detail": "false", "outputFormat": "json", "include_federated": str(FED).lower()}
        js = {}
        for attempt in range(4):
            try:
                r = requests.get(API, params=params, headers=HEAD, timeout=60)
                js = r.json() if r.status_code == 200 else {"status": r.status_code}
                break
            except Exception as e:
                print(f"{cid}: {e}, retry {attempt + 1}", flush=True)
                time.sleep(5)
        f.write_text(json.dumps(js))
        time.sleep(0.3)
    found.append(names_from(js))
    if (i + 1) % 50 == 0:
        print(f"queried {i + 1}/{len(cg)}", flush=True)

cg["datasets"] = [";".join(n) for n in found]
cg["n_datasets"] = [len(n) for n in found]
cg.to_file("cgs_cells.gpkg", driver="GPKG")
cg.drop(columns="geometry").to_csv("cgs_cells.csv", index=False)

ok = cg[(cg.n_datasets > 0) & ~cg.overlaps_existing]
lines = [f"cells {len(cg)}, Accurately Located {cg.acc_km.sum():.0f} km",
         f"cells with OpenTopography lidar: {(cg.n_datasets > 0).sum()} ({cg.loc[cg.n_datasets > 0, 'acc_km'].sum():.0f} km)",
         f"  of these overlapping existing rasters (excluded): {int((cg.n_datasets > 0).sum() - len(ok))}",
         f"usable cells: {len(ok)}, Accurately Located {ok.acc_km.sum():.0f} km, corridor {ok.corr_km2.sum():.0f} km2",
         "", "usable km by fault zone (top 30):"]
z = (ok.assign(zone=ok.zones.str.split(";")).explode("zone")
       .groupby("zone").acc_km.sum().sort_values(ascending=False))
lines.append(z.head(30).round(1).to_string())
ds = pd.Series([d for s in ok.datasets for d in s.split(";") if d]).value_counts()
lines += ["", "datasets covering usable cells (top 30, cell count):", ds.head(30).to_string()]
txt = "\n".join(lines)
Path("cgs_coverage_summary.txt").write_text(txt)
print(txt)
