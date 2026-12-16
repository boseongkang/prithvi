"""Which lighting was a hillshade made with, when the DTM is gone (2026-10-20)?
A gdaldem style hillshade is a closed function of slope and aspect:
    hs = 1 + 254 * (cos(alt) cos(slope) + sin(alt) sin(slope) cos(aspect - azimuth)),   clipped to 1..255
(make_channels.py formula, aspect clockwise from north). So the slope, aspect_sin and aspect_cos of the same folder
are enough to recompute it for every azimuth and altitude and see which one reproduces hillshade.tif.
Run on a folder with a known answer first (../garlock_central/ch is 315 / 45), then on the unknown one.

Usage (server, <work dir>/utah, fault_env):
    python hs_azimuth_check.py ../garlock_central/ch      # control, expect 315 / 45 with near 100% within 1
    python hs_azimuth_check.py ../garlock_ground          # Garlock training channels
Env: N (crop size in px, 3000), STEP (azimuth step in degrees, 1)
"""
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

ch = Path(sys.argv[1])
N = int(os.environ.get("N", "3000"))
STEP = float(os.environ.get("STEP", "1"))


def read(name, win):
    with rasterio.open(ch / name) as r:
        a = r.read(1, window=win).astype(np.float64)
        nd = r.nodata
    v = np.isfinite(a)
    if nd is not None:
        v &= a != nd
    return a, v


with rasterio.open(ch / "hillshade.tif") as r:
    H, W = r.height, r.width
win = Window(max(W // 2 - N // 2, 0), max(H // 2 - N // 2, 0), min(N, W), min(N, H))
hs, vh = read("hillshade.tif", win)
sl, vs = read("slope.tif", win)
s, v1 = read("aspect_sin.tif", win)
c, v2 = read("aspect_cos.tif", win)
v = vh & vs & v1 & v2 & (hs > 0) & ((s != 0) | (c != 0))
print(f"{ch}: crop {win.width}x{win.height}, {int(v.sum())} valid px | hillshade range {hs[v].min():.0f}..{hs[v].max():.0f} | "
      f"slope range {sl[v].min():.1f}..{sl[v].max():.1f} (degrees expected) | |aspect vector| median {np.median(np.hypot(s[v], c[v])):.3f} (1 expected)")
hs, sl, asp = hs[v], np.radians(sl[v]), np.arctan2(s[v], c[v])          # aspect clockwise from north
rng = np.random.default_rng(0)
idx = rng.choice(len(hs), size=min(len(hs), 400_000), replace=False)
hs, sl, asp = hs[idx], sl[idx], asp[idx]


def model(az, alt):
    a, z = np.radians(az), np.radians(alt)
    cang = np.cos(z) * np.cos(sl) + np.sin(z) * np.sin(sl) * np.cos(asp - a)
    return np.where(cang <= 0, 1, np.rint(1 + 254 * cang)).clip(1, 255)


best = []
for alt in (30, 35, 40, 45, 50, 55, 60):
    for az in np.arange(0, 360, STEP):
        d = np.abs(model(az, alt) - hs)
        best.append((float((d <= 1).mean()), float(np.median(d)), az, alt))
best.sort(key=lambda t: (-t[0], t[1]))
print("best matches (share of pixels within 1 grey level, median |diff|, azimuth, altitude):")
for w1, med, az, alt in best[:5]:
    print(f"  azimuth {az:6.1f}  altitude {alt:2d}  within 1: {100 * w1:5.1f}%  median |diff| {med:.1f}")
w1, med, az, alt = best[0]
for a2 in (315.0,):
    d = np.abs(model(a2, 45) - hs)
    print(f"reference 315 / 45: within 1 {100 * (d <= 1).mean():.1f}%, median |diff| {np.median(d):.1f}")
verdict = ("made with azimuth %.0f, altitude %d" % (az, alt)) if w1 > 0.9 else \
          "no gdaldem single direction hillshade reproduces it (other formula, z factor or multidirectional): inspect"
print("verdict:", verdict)
