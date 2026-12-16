"""Make the five model channels (plus aspect) from a 0.5 m DTM, the same way as pilot_b/ch and
pilot_c/ch (formulas recovered with match_channels.py, all six reproduced on Utah C):
  slope      degrees, Horn gradient (gdaldem slope)
  aspect     degrees clockwise from north, Horn, flat = -9999 (gdaldem aspect)
  hillshade  azimuth 315, altitude 45, z 1, Horn, byte 1 + 254 * cos rounded, nodata 0 (gdaldem hillshade)
  roughness  max minus min in 3x3 (gdaldem roughness)
  aspect_sin, aspect_cos   sin and cos of aspect in radians
Like gdaldem without -compute_edges, a pixel is nodata when any pixel of its 3x3 window is
nodata or outside the raster. Processed in row blocks to keep memory small.

Usage (server, <work dir>/utah, fault_env):
    python make_channels.py check                     # rebuild Utah C into ugrc/check_c and compare with pilot_c/ch
    python make_channels.py one <dtm.tif> <out_dir>   # one DTM
    python make_channels.py all                       # every ugrc/mosaic/*.tif -> ugrc/ch/<name>/
FLAT (env): what aspect_sin and aspect_cos hold where aspect is -9999: nodata (default) or zero.
"""
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import maximum_filter, minimum_filter

FLAT = os.environ.get("FLAT", "nodata")
ND = -9999.0
BLOCK = int(os.environ.get("BLOCK", "2000"))
NAMES = ["hillshade", "slope", "aspect", "aspect_sin", "aspect_cos", "roughness"]


def block_channels(z, valid, res):
    """z, valid include a one pixel halo; returns channels for the inner rows/cols."""
    ex, ny = res
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * ex)
    dy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * ny)
    ok = minimum_filter(valid.astype(np.uint8), size=3)[1:-1, 1:-1] > 0
    slope_r = np.arctan(np.hypot(dx, dy))
    asp = np.degrees(np.arctan2(dy, -dx))
    asp = np.where(asp > 90, 450 - asp, 90 - asp)
    asp = np.where(asp >= 360, asp - 360, asp)
    flat = (dx == 0) & (dy == 0)
    asp = np.where(flat, ND, asp)
    zen, azm = np.radians(45.0), np.radians((360 - 315 + 90) % 360)
    cang = np.cos(zen) * np.cos(slope_r) + np.sin(zen) * np.sin(slope_r) * np.cos(azm - np.arctan2(dy, -dx))
    hs = np.where(cang <= 0, 1, np.rint(1 + 254 * cang)).clip(1, 255)
    zz = z[1:-1, 1:-1]
    rough = (maximum_filter(z, size=3) - minimum_filter(z, size=3))[1:-1, 1:-1]
    fill = ND if FLAT == "nodata" else 0.0
    sin_ = np.where(flat, fill, np.sin(np.radians(asp)))
    cos_ = np.where(flat, fill, np.cos(np.radians(asp)))
    out = {"hillshade": np.where(ok, hs, 0).astype(np.uint8),
           "slope": np.where(ok, np.degrees(slope_r), ND),
           "aspect": np.where(ok, asp, ND),
           "aspect_sin": np.where(ok, sin_, ND),
           "aspect_cos": np.where(ok, cos_, ND),
           "roughness": np.where(ok, rough, ND)}
    del zz
    return out


def make(dtm, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dtm) as src:
        H, W = src.height, src.width
        res = (abs(src.transform.a), abs(src.transform.e))
        prof = src.profile.copy()
        prof.update(driver="GTiff", count=1, compress="lzw", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        dsts = {}
        for n in NAMES:
            p = dict(prof)
            p.update(dtype="uint8", nodata=0) if n == "hillshade" else p.update(dtype="float32", nodata=ND)
            dsts[n] = rasterio.open(out_dir / f"{n}.tif", "w", **p)
        for r0 in range(0, H, BLOCK):
            r1 = min(r0 + BLOCK, H)
            y0, y1 = max(r0 - 1, 0), min(r1 + 1, H)
            m = src.read(1, window=Window(0, y0, W, y1 - y0), masked=True)
            z = m.filled(np.nan).astype(np.float64)
            v = ~np.ma.getmaskarray(m) & np.isfinite(z)
            # pad to a full one pixel halo; outside the raster counts as nodata (gdaldem edge rule)
            top = 1 if r0 == 0 else 0
            bot = 1 if r1 == H else 0
            z = np.pad(z, ((top, bot), (1, 1)), constant_values=np.nan)
            v = np.pad(v, ((top, bot), (1, 1)), constant_values=False)
            z = np.where(v, z, 0.0)
            ch = block_channels(z, v, res)
            for n in NAMES:
                dsts[n].write(ch[n].astype(dsts[n].dtypes[0]), 1, window=Window(0, r0, W, r1 - r0))
        for d in dsts.values():
            d.close()
    print(f"{dtm} -> {out_dir} ({W}x{H})", flush=True)


def check():
    out = Path("ugrc/check_c")
    make("pilot_c/output_be.tif", out)
    with rasterio.open("pilot_c/ch/aspect.tif") as r:
        asp_ref = r.read(1)
    flat_ref = asp_ref == ND
    for n in NAMES:
        with rasterio.open(f"pilot_c/ch/{n}.tif") as r:
            ref = r.read(1).astype(np.float64); nr = r.nodata
        with rasterio.open(out / f"{n}.tif") as r:
            new = r.read(1).astype(np.float64); nn = r.nodata
        vr, vn = ref != nr, new != nn
        both = vr & vn
        diff = np.abs(ref[both] - new[both])
        if n == "aspect":
            diff = np.minimum(diff, 360 - diff)
        print(f"{n:11s} valid old {100*vr.mean():6.2f}% new {100*vn.mean():6.2f}% | disagree on validity "
              f"{int((vr != vn).sum())} px | p99 |diff| {np.percentile(diff, 99):.4g} max {diff.max():.4g}")
        if n in ("aspect_sin", "aspect_cos") and flat_ref.any():
            vals = ref[flat_ref]
            print(f"            existing value where aspect is flat: nodata {100*(vals == nr).mean():.1f}%, "
                  f"zero {100*(vals == 0).mean():.1f}% ({int(flat_ref.sum())} px)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        check()
    elif mode == "one":
        make(sys.argv[2], sys.argv[3])
    elif mode == "all":
        for t in sorted(Path("ugrc/mosaic").glob("*.tif")):
            o = Path("ugrc/ch") / t.stem
            if (o / "roughness.tif").exists():
                continue
            make(t, o)
