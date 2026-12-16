"""Find how the existing Utah channels (pilot_c/ch) were computed from the DTM, by
recomputing candidates on a crop of pilot_c/output_be.tif and comparing pixel by pixel.

Candidates (numpy versions of the gdaldem formulas, Horn 3x3 gradient unless noted):
  slope      degrees (Horn), degrees (Zevenbergen Thorne), percent
  aspect     degrees clockwise from north, four sign conventions, flat = -9999
  hillshade  azimuth 315, altitude 45, z 1, gdaldem byte scaling 1 + 254 * cos
             (also multidirectional is NOT tried: reported as a mismatch if used)
  roughness  max minus min in 3x3 (gdaldem roughness), standard deviation in 3x3
  aspect_sin / aspect_cos   sin / cos of the existing aspect.tif in radians (flat handling checked)
For each channel the best candidate is printed with correlation and absolute differences.
A channel is reproduced when its 99th percentile absolute difference is tiny compared to its range.

Usage (server, <work dir>/utah, fault_env):
    python match_channels.py [dtm] [channel_dir]      defaults pilot_c/output_be.tif pilot_c/ch
"""
import sys

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

DTM = sys.argv[1] if len(sys.argv) > 1 else "pilot_c/output_be.tif"
CH = sys.argv[2] if len(sys.argv) > 2 else "pilot_c/ch"
N = 3000

with rasterio.open(DTM) as r:
    H, W = r.height, r.width
    win = Window(max(W // 2 - N // 2, 0), max(H // 2 - N // 2, 0), min(N, W), min(N, H))
    z = r.read(1, window=win, masked=True)
    res = abs(r.transform.a), abs(r.transform.e)
    grid = (r.height, r.width, r.transform)
valid = ~np.ma.getmaskarray(z)
z = z.filled(np.nan).astype(np.float64)
print(f"DTM {DTM}: {W}x{H}, res {res}, crop {win.width}x{win.height}, valid {100*valid.mean():.1f}%")


def ch(name):
    with rasterio.open(f"{CH}/{name}.tif") as r:
        same = (r.height, r.width) == grid[:2] and r.transform.almost_equals(grid[2])
        a = r.read(1, window=win, masked=True)
        return a.astype(np.float64).filled(np.nan), same, r.dtypes[0], r.nodata


P = np.pad(z, 1, mode="edge")
a, b, c = P[:-2, :-2], P[:-2, 1:-1], P[:-2, 2:]
d, e, f = P[1:-1, :-2], P[1:-1, 1:-1], P[1:-1, 2:]
g, h, i = P[2:, :-2], P[2:, 1:-1], P[2:, 2:]
ex, ny = res
dx_h = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * ex)
dy_h = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * ny)      # positive towards the south (row increases)
dx_z = (f - d) / (2 * ex)
dy_z = (h - b) / (2 * ny)
inner = valid.copy()
inner[[0, -1], :] = False; inner[:, [0, -1]] = False
inner &= maximum_filter(~valid, size=3) == 0


def aspect_from(dx, dy, variant):
    # gdaldem: aspect = atan2(dy, -dx) in degrees, then 90 - a (or 450 - a), clockwise from north
    sx, sy = variant
    asp = np.degrees(np.arctan2(sy * dy, -sx * dx))
    asp = np.where(asp > 90, 450 - asp, 90 - asp)
    asp = np.where(asp >= 360, asp - 360, asp)
    return np.where((dx == 0) & (dy == 0), -9999.0, asp)


def hillshade(dx, dy, az=315.0, alt=45.0):
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(dy, -dx)
    zen = np.radians(90 - alt)
    azm = np.radians((360 - az + 90) % 360)
    cang = np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(azm - aspect)
    return np.where(cang <= 0, 1, 1 + 254 * cang)


def report(name, cands, circular=False):
    ref, same, dt, nod = ch(name)
    m = inner & np.isfinite(ref)
    if nod is not None:
        m &= ref != nod
    rows = []
    for label, v in cands.items():
        mm = m & np.isfinite(v) & (v != -9999)
        x, y = v[mm], ref[mm]
        diff = np.abs(x - y)
        if circular:
            diff = np.minimum(diff, 360 - diff)
        cc = np.corrcoef(x, y)[0, 1] if x.size > 2 and x.std() > 0 and y.std() > 0 else np.nan
        rows.append((np.percentile(diff, 99), label, cc, np.median(diff)))
    rows.sort()
    rng = np.nanpercentile(ref[m], 99) - np.nanpercentile(ref[m], 1)
    print(f"\n{name}  (same grid as DTM: {same}, dtype {dt}, nodata {nod}, 1..99% range {rng:.4g})")
    for p99, label, cc, med in rows:
        print(f"  {label:34s} corr {cc:7.4f}  median |diff| {med:.4g}  p99 |diff| {p99:.4g}")
    best = rows[0]
    ok = best[0] < max(0.01 * rng, 1.01 if np.issubdtype(np.dtype(dt), np.integer) else 0)   # byte channels: rounding
    print(f"  -> best: {best[1]} | {'REPRODUCED' if ok else 'not reproduced exactly'}")
    return best[1], ok


res_ = {}
res_["slope"] = report("slope", {
    "degrees Horn": np.degrees(np.arctan(np.hypot(dx_h, dy_h))),
    "degrees Zevenbergen Thorne": np.degrees(np.arctan(np.hypot(dx_z, dy_z))),
    "percent Horn": 100 * np.hypot(dx_h, dy_h)})
res_["aspect"] = report("aspect", {f"Horn signs {v}": aspect_from(dx_h, dy_h, v)
                                   for v in [(1, 1), (1, -1), (-1, 1), (-1, -1)]}, circular=True)
res_["hillshade"] = report("hillshade", {
    "az 315 alt 45 Horn": hillshade(dx_h, dy_h),
    "az 315 alt 45 Horn, dy flipped": hillshade(dx_h, -dy_h),
    "az 315 alt 45 Zevenbergen": hillshade(dx_z, dy_z)})
rough_mm = maximum_filter(z, size=3) - minimum_filter(z, size=3)
mean = uniform_filter(z, 3); sq = uniform_filter(z * z, 3)
res_["roughness"] = report("roughness", {
    "max minus min 3x3 (gdaldem)": rough_mm,
    "std 3x3": np.sqrt(np.maximum(sq - mean ** 2, 0))})

asp_ref, *_ = ch("aspect")
for nm, fn in (("aspect_sin", np.sin), ("aspect_cos", np.cos)):
    flat = asp_ref == -9999
    cands = {f"{fn.__name__}(radians(aspect.tif)), flat {fv}": np.where(flat, fv, fn(np.radians(asp_ref)))
             for fv in (0.0, np.nan)}
    res_[nm] = report(nm, cands)

print("\nsummary:", {k: ("OK " if v[1] else "NO ") + v[0] for k, v in res_.items()})
