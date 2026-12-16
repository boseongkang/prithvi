"""Download every CGS Alquist-Priolo fault trace (California) and summarize it.

Source: CGS Earthquake Hazard Zones, SHP_Fault_Traces MapServer layer 0 (EPSG:3310).
Fields: QUAD_NAME, FAULT_NAME, FAULT_ZONE, LINE_TYPE, LINE_STYLE, COMMENTS.
Mapped at 1:24,000 (CGS metadata); positional accuracy not characterized by CGS.
Use constraint (CGS metadata): no redistribution without CGS permission, except
personal use and publication with citation. Keep the downloaded file out of the public repo.

Usage (server, <work dir>/california, fault_env):
    python cgs_ap_traces.py            # download (paged, 1000 per request) + summary
    python cgs_ap_traces.py summary    # summary of the saved file only
Outputs: cgs_ap_traces.gpkg (EPSG:3310), cgs_ap_summary.txt, cgs_ap_zones_accurate.csv
"""
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

URL = ("https://gis.conservation.ca.gov/server/rest/services/"
       "CGS_Earthquake_Hazard_Zones/SHP_Fault_Traces/MapServer/0/query")
OUT = Path("cgs_ap_traces.gpkg")
HEAD = {"User-Agent": "fault-research-sjsu/1.0"}


def download():
    parts, off = [], 0
    while True:
        params = {"where": "1=1", "outFields": "*", "outSR": 3310, "f": "geojson",
                  "resultOffset": off, "resultRecordCount": 1000, "orderByFields": "OBJECTID"}
        for attempt in range(5):
            try:
                r = requests.get(URL, params=params, headers=HEAD, timeout=120)
                r.raise_for_status()
                js = r.json()
                break
            except Exception as e:  # network hiccup: wait and retry
                print(f"offset {off}: {e}, retry {attempt + 1}", flush=True)
                time.sleep(10)
        else:
            raise SystemExit(f"failed at offset {off}")
        feats = js.get("features", [])
        if not feats:
            break
        g = gpd.GeoDataFrame.from_features(feats, crs="EPSG:3310")
        parts.append(g)
        off += len(feats)
        print(f"downloaded {off}", flush=True)
        if len(feats) < 1000 and not js.get("exceededTransferLimit"):
            break
    gdf = pd.concat(parts, ignore_index=True)
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:3310")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf = gdf.drop_duplicates(subset="OBJECTID")
    gdf.to_file(OUT, driver="GPKG")
    print(f"saved {len(gdf)} features -> {OUT}")
    return gdf


def summary(gdf):
    gdf = gdf.copy()
    gdf["km"] = gdf.geometry.length / 1000.0
    lines = [f"features {len(gdf)}, total length {gdf.km.sum():.0f} km", "", "by LINE_TYPE:"]
    t = gdf.groupby("LINE_TYPE").agg(n=("km", "size"), km=("km", "sum")).sort_values("km", ascending=False)
    t["share_km"] = (100 * t.km / t.km.sum()).round(1)
    lines.append(t.round(1).to_string())
    acc = gdf[gdf.LINE_TYPE.fillna("").str.strip().str.lower() == "accurately located"]
    z = (acc.groupby("FAULT_ZONE").agg(n=("km", "size"), km=("km", "sum"),
                                       quads=("QUAD_NAME", lambda s: ";".join(sorted(set(map(str, s))))))
         .sort_values("km", ascending=False))
    z.round(2).to_csv("cgs_ap_zones_accurate.csv")
    lines += ["", f"Accurately Located: {len(acc)} features, {acc.km.sum():.0f} km in {acc.FAULT_ZONE.nunique()} fault zones",
              "top 25 zones by Accurately Located length:", z.head(25)[["n", "km"]].round(1).to_string()]
    c = gdf.COMMENTS.fillna("").str.lower()
    lid = gdf[c.str.contains("lidar")]
    lines += ["", f"features whose COMMENTS mention lidar: {len(lid)} ({lid.km.sum():.0f} km)"]
    txt = "\n".join(lines)
    Path("cgs_ap_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(gpd.read_file(OUT))
    else:
        summary(download())
