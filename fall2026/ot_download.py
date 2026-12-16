"""Download OpenTopography hosted bare earth DEM tiles only around Accurately Located CGS traces.

How the data is stored (checked on SoCAL_be): the STAC item
https://portal.opentopography.org/stac/items/<DS>_be.json lists ArcInfo grid tiles
(folders like fg295_3816 with dblbnd/hdr/prj/sta/w001001/w001001x .adf files), each asset
with a WGS84 bbox. A tile is about 1 km x 1 km; w001001.adf of 16.4 MB fits 0.5 m float32.

Modes (server, <work dir>/california, fault_env):
    python ot_download.py plan                 # tiles and GB per dataset and per fault zone, nothing downloaded
    ZONES="Hayward Fault Zone,Owens Valley Fault Zone" python ot_download.py download
    python ot_download.py mosaic               # one GeoTIFF per (dataset, 10 km cell) -> ot_mosaic/
Env:
    DATASETS  priority order (default "SoCAL,NCAL,CA05USGSB4,B4,NSAF,Salton_Sea,Napa,SONOMA_LIDAR")
              each tile area is taken from the first dataset in this list that covers it
    ZONES     comma separated FAULT_ZONE names to download (download mode); empty = all usable
    BUF       corridor half width in m around Accurately Located traces (default 1000)
Inputs: cgs_ap_traces.gpkg, cgs_cells.gpkg (from cgs_lidar_coverage.py)
Licence: check each dataset's STAC collection (SoCAL is CC BY 4.0) and cite its DOI.
"""
import json
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import box

MODE = sys.argv[1] if len(sys.argv) > 1 else "plan"
DATASETS = [d.strip() for d in os.environ.get(
    "DATASETS", "SoCAL,NCAL,CA05USGSB4,B4,NSAF,Salton_Sea,Napa,SONOMA_LIDAR").split(",") if d.strip()]
ZONES = [z.strip() for z in os.environ.get("ZONES", "").split(",") if z.strip()]
BUF = float(os.environ.get("BUF", "1000"))
# areas used as test sets before, never downloaded for training (EPSG:3310 boxes, plus GUARD m around them)
# none by default: set EXCLUDE_3310 to the boxes of your own held out areas
EXCLUDE_BOXES = [tuple(float(v) for v in b.split(",")) for b in
                 os.environ.get("EXCLUDE_3310", "").split(";") if b.strip()]
GUARD = float(os.environ.get("GUARD", "2000"))
STAC = "https://portal.opentopography.org/stac"
HEAD = {"User-Agent": "fault-research-sjsu/1.0"}
CACHE = Path("ot_stac"); CACHE.mkdir(exist_ok=True)
TILES = Path("ot_tiles")


def get_json(url, cache):
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEAD, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            cache.write_text(r.text)
            return r.json()
        except Exception as e:
            print(f"{url}: {e}, retry {attempt + 1}", flush=True)
            time.sleep(5)
    return None


def bare_earth_items(ds):
    """Item JSONs of a dataset that hold bare earth tiles (id ending in _be)."""
    col = get_json(f"{STAC}/{ds}_collection.json", CACHE / f"{ds}_collection.json")
    if col is None:
        print(f"{ds}: no STAC collection, skipped")
        return []
    hrefs = [l["href"] for l in col.get("links", []) if l.get("rel") == "item"]
    be = [h for h in hrefs if h.rstrip("/").split("/")[-1].replace(".json", "").endswith("_be")]
    if not be:
        print(f"{ds}: items {[h.split('/')[-1] for h in hrefs]} (no _be item, skipped)")
    return [get_json(h, CACHE / h.split("/")[-1]) for h in be]


def tile_table(ds):
    rows, exts = {}, {}
    for item in bare_earth_items(ds):
        if not item:
            continue
        for key, a in item.get("assets", {}).items():
            href = a.get("href", "")
            ext = href.rsplit(".", 1)[-1].lower() if "." in href.rsplit("/", 1)[-1] else "(none)"
            exts[ext] = exts.get(ext, 0) + 1
            if ext == "adf":            # ArcInfo grid: one tile = one folder of .adf files
                tile = href.rsplit("/", 1)[0]
            elif ext in ("tif", "tiff"):  # GeoTIFF: one tile = one file
                tile = href
            else:
                continue
            t = rows.setdefault(tile, {"dataset": ds, "item": item.get("id"), "folder": tile, "kind": ext,
                                       "bbox": a.get("bbox"), "files": [], "bytes": 0})
            t["files"].append((href, int(a.get("file:size", 0))))
            t["bytes"] += int(a.get("file:size", 0))
    if not rows:
        if exts:
            print(f"{ds}: bare earth item found but no .adf or .tif assets, extensions seen: {exts}")
        return gpd.GeoDataFrame(columns=["dataset", "folder", "geometry"], geometry="geometry", crs=4326)
    df = pd.DataFrame(rows.values())
    df = df[df.bbox.notna()]
    return gpd.GeoDataFrame(df, geometry=[box(*b) for b in df.bbox], crs=4326)


def local_path(ds, tile, kind):
    """ArcInfo grid: folder of .adf files; GeoTIFF: the file itself."""
    name = tile.rsplit("/", 1)[-1]
    return TILES / ds / name if kind == "adf" else TILES / ds / "tif" / name


# corridor of Accurately Located traces inside usable cells
tr = gpd.read_file("cgs_ap_traces.gpkg")
acc = tr[tr.LINE_TYPE.fillna("").str.strip().str.lower() == "accurately located"].copy()
acc["FAULT_ZONE"] = acc.FAULT_ZONE.fillna("(no zone name)")
cells = gpd.read_file("cgs_cells.gpkg")
usable = cells[(cells.n_datasets > 0) & ~cells.overlaps_existing.astype(bool)]
corr = gpd.GeoDataFrame(acc[["FAULT_ZONE"]], geometry=acc.buffer(BUF), crs=3310)
corr = gpd.clip(corr, usable.geometry.union_all())

# tiles of every dataset, keep those touching the corridor, first dataset wins where they overlap
all_t, taken = [], None
for ds in DATASETS:
    t = tile_table(ds)
    if t.empty:
        print(f"{ds}: no tiles")
        continue
    t = t.to_crs(3310)
    for bx in EXCLUDE_BOXES:
        drop = t.geometry.intersects(box(*bx).buffer(GUARD))
        if drop.any():
            print(f"{ds}: {int(drop.sum())} tiles dropped near excluded test area {bx}")
        t = t[~drop]
    hit = gpd.sjoin(t, corr, predicate="intersects")
    zones = hit.groupby(level=0).FAULT_ZONE.agg(lambda s: ";".join(sorted(set(s))))
    t = t.loc[zones.index].copy()
    t["zones"] = zones
    if taken is not None:
        t = t[~t.geometry.centroid.within(taken)]
    if t.empty:
        print(f"{ds}: no tiles near Accurately Located traces (or all covered by earlier datasets)")
        continue
    cx, cy = t.geometry.centroid.x, t.geometry.centroid.y      # same 10 km grid as cgs_lidar_coverage.py
    t["cell_id"] = [f"c{int((x // 10000) * 10)}_{int((y // 10000) * 10)}" for x, y in zip(cx, cy)]
    all_t.append(t)
    u = t.geometry.union_all()
    taken = u if taken is None else taken.union(u)
    print(f"{ds}: {len(t)} tiles near Accurately Located traces, {t.bytes.sum() / 1e9:.1f} GB", flush=True)

if not all_t:
    raise SystemExit("no tiles found; check DATASETS names against cgs_coverage_summary.txt")
T = gpd.GeoDataFrame(pd.concat(all_t), crs=3310)
T.drop(columns=["files", "bbox"]).to_file("ot_tiles_plan.gpkg", driver="GPKG")

# per zone summary (a tile near two zones counts for both; GB total below is exact)
z = T.assign(zone=T.zones.str.split(";")).explode("zone")
zs = z.groupby("zone").agg(tiles=("folder", "size"), gb=("bytes", lambda b: b.sum() / 1e9))
zs = zs.join(acc.assign(km=acc.length / 1000).groupby("FAULT_ZONE").km.sum().rename("acc_km_total"))
zs = zs.sort_values("tiles", ascending=False)
zs.round(2).to_csv("ot_plan_zones.csv")

if MODE == "plan":
    print(f"\nall usable: {len(T)} tiles, {T.bytes.sum() / 1e9:.1f} GB (DTM only, before channels)")
    print("\nper fault zone (top 40):")
    print(zs.head(40).round(2).to_string())
    print("\nfull list: ot_plan_zones.csv; tile footprints: ot_tiles_plan.gpkg")

elif MODE == "download":
    sel = T if not ZONES else T[T.zones.apply(lambda s: any(zz in s.split(";") for zz in ZONES))]
    print(f"downloading {len(sel)} tiles, {sel.bytes.sum() / 1e9:.1f} GB")
    for k, (_, row) in enumerate(sel.iterrows(), 1):
        lp = local_path(row.dataset, row.folder, row.kind)
        out = lp if row.kind == "adf" else lp.parent
        out.mkdir(parents=True, exist_ok=True)
        for href, size in row.files:
            f = out / href.rsplit("/", 1)[-1]
            if f.exists() and f.stat().st_size == size:
                continue
            for attempt in range(4):
                try:
                    with requests.get(href, headers=HEAD, stream=True, timeout=300) as r:
                        r.raise_for_status()
                        with open(f, "wb") as fh:
                            for chunk in r.iter_content(1 << 20):
                                fh.write(chunk)
                    if size == 0 or f.stat().st_size == size:
                        break
                except Exception as e:
                    print(f"{href}: {e}, retry {attempt + 1}", flush=True)
                    time.sleep(5)
        if k % 20 == 0 or k == len(sel):
            print(f"{k}/{len(sel)} tiles", flush=True)
    log = Path("ot_tiles_downloaded.csv")
    sel.drop(columns=["files", "bbox", "geometry"]).to_csv(log, mode="a", header=not log.exists(), index=False)

elif MODE == "mosaic":
    import warnings
    import numpy as np
    import rasterio
    from rasterio.merge import merge
    warnings.filterwarnings("ignore", message="Ignoring nodata value")
    out_dir = Path("ot_mosaic"); out_dir.mkdir(exist_ok=True)
    def ready(r):
        lp = local_path(r.dataset, r.folder, r.kind)
        return (lp / "w001001.adf").exists() if r.kind == "adf" else lp.exists()
    have = T[[ready(r) for r in T.itertuples()]]
    for (ds, cid), g in have.groupby(["dataset", "cell_id"]):
        dst = out_dir / f"{ds}_{cid}.tif"
        if dst.exists():
            continue
        srcs = [rasterio.open(local_path(ds, f, k)) for f, k in zip(g.folder, g.kind)]
        arr, trf = merge(srcs, nodata=-9999.0)   # default merge returns all zeros with the ArcInfo -3.4e38 nodata (rasterio 1.4)
        prof = srcs[0].profile.copy()
        # ArcInfo grids use -3.4e38 as nodata; store a plain -9999 so every later step masks it reliably
        a = arr[0].astype("float32")
        bad = ~np.isfinite(a) | (a < -1e30) | (a == -9999.0)
        if srcs[0].nodata is not None:
            bad |= a == np.float32(srcs[0].nodata)
        a[bad] = -9999.0
        prof.update(driver="GTiff", height=arr.shape[1], width=arr.shape[2], transform=trf, count=1,
                    dtype="float32", compress="lzw", tiled=True, blockxsize=512, blockysize=512,
                    BIGTIFF="IF_SAFER", nodata=-9999.0)
        with rasterio.open(dst, "w", **prof) as d:
            d.write(a, 1)
        res = srcs[0].res
        for s in srcs:
            s.close()
        v = a[~bad]
        print(f"{dst}: {len(g)} tiles, {arr.shape[2]}x{arr.shape[1]} px, res {res}, valid {100 * v.size / a.size:.0f}%, "
              f"elev {v.min():.0f} to {v.max():.0f} m" if v.size else f"{dst}: no valid pixels", flush=True)
