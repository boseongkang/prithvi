"""Plan a full Utah DTM download along the RI-280 lines, organised by Wasatch section.

For every SectionName: labelled length per MappingConstraint, the area of a corridor
(BUF_M on both sides of every line), and whether the section touches box B (train)
or box C (test). The corridor of each section is cut into request tiles of at most
TILE_KM on a side (only tiles that touch the corridor are kept), with UTM and lon/lat
bounds for OpenTopography (UGS Wasatch Front 0.5 m, OTSDEM.122014.26912.1).
Dataset coverage is NOT checked: compare the tiles with the dataset footprint on the
OpenTopography map before requesting.

Writes utah_sections.csv, utah_tiles.csv and utah_corridor.gpkg (open in QGIS).

Usage (server, <work dir>/utah, fault_env):
    python utah_sections.py [BUF_M] [TILE_KM]      defaults 1000 m, 10 km
"""
import sys

import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import Transformer
from shapely.geometry import box

GPKG = "utah_ri280_10k.gpkg"
BUF_M = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
TILE = (float(sys.argv[2]) if len(sys.argv) > 2 else 10.0) * 1000
B = box(435000, 4470000, 440000, 4480000)
C = box(420000, 4540000, 425000, 4550000)
PX_GB = 4 * (1 / 0.5) ** 2 / 1e9          # float32 bytes per m2 at 0.5 m, in GB

g = gpd.read_file(GPKG).to_crs(epsg=26912)
g["SectionName"] = g["SectionName"].fillna(g["FaultZone"].fillna("unknown") + " (no section)")
to_ll = Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

rows, tiles, corr = [], [], []
for sec, d in g.groupby("SectionName"):
    L = d.groupby("MappingConstraint").geometry.apply(lambda s: s.length.sum() / 1000)
    cor = d.geometry.buffer(BUF_M).union_all()
    corr.append({"SectionName": sec, "geometry": cor})
    role = "TEST (C)" if cor.intersects(C) else ("TRAIN now (B)" if cor.intersects(B) else "")
    x0, y0, x1, y1 = cor.bounds
    n_t, a_t = 0, 0.0
    for x in np.arange(np.floor(x0 / TILE) * TILE, x1, TILE):
        for y in np.arange(np.floor(y0 / TILE) * TILE, y1, TILE):
            t = box(x, y, x + TILE, y + TILE).intersection(cor)
            if t.is_empty:
                continue
            tx0, ty0, tx1, ty1 = t.bounds
            (w, s), (e, n) = to_ll.transform(tx0, ty0), to_ll.transform(tx1, ty1)
            tiles.append({"section": sec, "xmin": round(tx0), "ymin": round(ty0), "xmax": round(tx1), "ymax": round(ty1),
                          "west": round(w, 5), "south": round(s, 5), "east": round(e, 5), "north": round(n, 5),
                          "bbox_km2": round((tx1 - tx0) * (ty1 - ty0) / 1e6, 1)})
            n_t += 1; a_t += (tx1 - tx0) * (ty1 - ty0)
    rows.append({"section": sec, "role": role,
                 "well_km": round(L.get("Well Constrained", 0), 1),
                 "moderate_km": round(L.get("Moderately Constrained", 0), 1),
                 "inferred_km": round(L.get("Inferred", 0), 1),
                 "corridor_km2": round(cor.area / 1e6, 1),
                 "tiles": n_t, "tile_bbox_km2": round(a_t / 1e6, 1),
                 "approx_GB": round(a_t * PX_GB, 1)})

df = pd.DataFrame(rows).sort_values("well_km", ascending=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(f"corridor {BUF_M:.0f} m each side, tiles up to {TILE/1000:.0f} km; GB = uncompressed float32 of tile boxes")
print(df.to_string(index=False))
print(f"\ntotal: Well {df.well_km.sum():.1f} km, corridor {df.corridor_km2.sum():.0f} km2, "
      f"{df.tiles.sum()} tiles, {df.tile_bbox_km2.sum():.0f} km2 of boxes, about {df.approx_GB.sum():.0f} GB")
print("constraint values in the file:", sorted(g.MappingConstraint.dropna().unique()))
df.to_csv("utah_sections.csv", index=False)
pd.DataFrame(tiles).to_csv("utah_tiles.csv", index=False)
gpd.GeoDataFrame(corr, crs="EPSG:26912").to_file("utah_corridor.gpkg", driver="GPKG")
print("wrote utah_sections.csv, utah_tiles.csv, utah_corridor.gpkg")
