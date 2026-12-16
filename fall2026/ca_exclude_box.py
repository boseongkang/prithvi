"""Train indices of a California patch set whose centre lies inside a box polygon plus a buffer, saved as a .npy for
train_dino_next.py COARSE_EXCLUDE (or merge_patches.py EXCLUDE). Used to keep the central Garlock test block
(unpublished expert mapping) out of the CGS coarse label pool: 252 patch centres lie inside the box and 97 more within 1 km.
The train index order is the order of the split == train rows of patches.csv, which is how
make_patches_california.py wrote train_images.npy.

Usage (server, <work dir>/california, fault_env):
    python ca_exclude_box.py patches_ca_p512 ../garlock_central/garlock_central_expert.gpkg 1000
writes patches_ca_p512/exclude_gc.npy
"""
import csv
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import Point

pdir, box_path = Path(sys.argv[1]), sys.argv[2]
buf = float(sys.argv[3]) if len(sys.argv) > 3 else 1000.0
ch = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("ot_ch")
rows = [r for r in csv.DictReader(open(pdir / "patches.csv")) if r["split"] == "train"]
n = np.load(pdir / "train_images.npy", mmap_mode="r").shape[0]
assert n == len(rows), f"train_images.npy has {n} patches but patches.csv has {len(rows)} train rows"
bx = gpd.read_file(box_path, layer="box")
geo, inside, near = {}, [], []
for i, r in enumerate(rows):
    m = r["mosaic"]
    if m not in geo:
        with rasterio.open(ch / m / "slope.tif") as s:
            g = bx.to_crs(s.crs).union_all()
        geo[m] = (g, g.buffer(buf))
    p = Point(float(r["cx"]), float(r["cy"]))
    if geo[m][0].contains(p):
        inside.append(i)
    elif geo[m][1].contains(p):
        near.append(i)
ex = np.array(sorted(inside + near), dtype=np.int64)
np.save(pdir / "exclude_gc.npy", ex)
nf = sum(rows[i]["fault"] == "1" for i in ex)
print(f"{pdir}: {len(rows)} train patches | inside the box {len(inside)}, within {buf:.0f} m {len(near)} "
      f"-> excluded {len(ex)} ({nf} fault) -> {pdir / 'exclude_gc.npy'}")
