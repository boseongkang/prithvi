"""Input variants for the shortcut tests (Track A, 2026-10-19): folders that predict_region_v8.py reads like an
ordinary channel folder, so an existing checkpoint can be scored on altered inputs with no retraining.

Variants (channel groups h = hillshade, s = slope, a = aspect_sin + aspect_cos, r = roughness):
  mean_<letters>   the named groups replaced by their own mean over valid pixels (nodata kept), all 15 non empty
                   subsets; with the unchanged folder these are the 16 coalitions of a 4 player Shapley value
  aspect_rot090, aspect_rot180   aspect vector rotated by that angle (sin, cos recomputed; nodata kept)
  aspect_rot090_noh, aspect_rot180_noh   the same rotation with the hillshade replaced by its mean: separates
                   "the model reads the absolute facing direction" (drop stays without hillshade) from "the model
                   checks that aspect agrees with the hillshade" (drop disappears once there is no hillshade)
  hs_az000 ... hs_az315          hillshade recomputed from the DTM at that azimuth (altitude 45, make_channels.py
                                 formulas); hs_az315 reproduces the original and is the recomputation check
  orig             symlinks to the original channels (same pipeline as the variants, the reference row)
Unchanged channels are symlinked, so a variant folder costs one or two rasters. Processing is in row blocks.
Normalization: predict with STATS_DIR=<original folder> so the (1, 99) percentiles come from the real channels
(a mean replaced channel has no spread and its own percentiles would be degenerate).

Usage (server, <work dir>/utah, fault_env):
    python channel_variants.py ../garlock_central/ch ../garlock_central/output_be.tif ../garlock_central/variants
    python channel_variants.py pilot_c/ch pilot_c/output_be.tif pilot_c/variants
Env: ONLY (variant names to build, space or comma separated), BLOCK (rows per block, 2000), AZ (comma list of azimuths).
"""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import minimum_filter

ND = -9999.0
BLOCK = int(os.environ.get("BLOCK", "2000"))
GROUPS = {"h": ["hillshade"], "s": ["slope"], "a": ["aspect_sin", "aspect_cos"], "r": ["roughness"]}
FILES = ["hillshade", "slope", "aspect_sin", "aspect_cos", "roughness"]
AZ = [int(a) for a in os.environ.get("AZ", "0,45,90,135,180,225,270,315").split(",")]
ONLY = os.environ.get("ONLY", "").replace(",", " ").split()          # space or comma separated, as in shortcut_run.sh


def blocks(H):
    for r0 in range(0, H, BLOCK):
        yield r0, min(r0 + BLOCK, H)


def link(src, dst):
    if dst.is_symlink() and Path(os.readlink(dst)) == src.resolve():
        return                                   # already there; safe to rerun while a prediction reads it
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src.resolve())


def valid_mean(path):
    """mean over valid pixels (finite, not nodata), two pass free: running sum."""
    with rasterio.open(path) as r:
        nd = r.nodata
        s, n = 0.0, 0
        for r0, r1 in blocks(r.height):
            a = r.read(1, window=Window(0, r0, r.width, r1 - r0)).astype(np.float64)
            v = np.isfinite(a)
            if nd is not None:
                v &= a != nd
            s += float(a[v].sum()); n += int(v.sum())
    return s / max(n, 1)


def write_like(src_path, dst_path, fn):
    """dst = fn(block array, valid mask) written with the source profile; nodata pixels keep the source nodata."""
    with rasterio.open(src_path) as r:
        prof = r.profile.copy()
        prof.update(compress="lzw", BIGTIFF="IF_SAFER")
        nd = r.nodata
        with rasterio.open(dst_path, "w", **prof) as d:
            for r0, r1 in blocks(r.height):
                w = Window(0, r0, r.width, r1 - r0)
                a = r.read(1, window=w)
                af = a.astype(np.float64)
                v = np.isfinite(af)
                if nd is not None:
                    v &= af != nd
                out = fn(af, v)
                out = np.where(v, out, nd if nd is not None else 0)
                d.write(out.astype(prof["dtype"]), 1, window=w)


def mean_variant(ch, out, letters):
    out.mkdir(parents=True, exist_ok=True)
    repl = [n for l in letters for n in GROUPS[l]]
    for n in FILES:
        src, dst = ch / f"{n}.tif", out / f"{n}.tif"
        if n not in repl:
            link(src, dst); continue
        if dst.exists():
            continue
        m = valid_mean(src)
        write_like(src, dst, lambda a, v, m=m: np.full_like(a, m))
        print(f"  {out.name}: {n} -> constant {m:.4g}", flush=True)


def aspect_variant(ch, out, deg, noh=False):
    out.mkdir(parents=True, exist_ok=True)
    for n in ("slope", "roughness") + (() if noh else ("hillshade",)):
        link(ch / f"{n}.tif", out / f"{n}.tif")
    if noh and not (out / "hillshade.tif").exists():
        m = valid_mean(ch / "hillshade.tif")
        write_like(ch / "hillshade.tif", out / "hillshade.tif", lambda a, v, m=m: np.full_like(a, m))
        print(f"  {out.name}: hillshade -> constant {m:.4g}", flush=True)
    if (out / "aspect_cos.tif").exists():
        return
    th = np.radians(deg)
    with rasterio.open(ch / "aspect_sin.tif") as rs, rasterio.open(ch / "aspect_cos.tif") as rc:
        prof = rs.profile.copy(); prof.update(compress="lzw", BIGTIFF="IF_SAFER")
        nds, ndc = rs.nodata, rc.nodata
        with rasterio.open(out / "aspect_sin.tif", "w", **prof) as ds, rasterio.open(out / "aspect_cos.tif", "w", **prof) as dc:
            for r0, r1 in blocks(rs.height):
                w = Window(0, r0, rs.width, r1 - r0)
                s = rs.read(1, window=w).astype(np.float64); c = rc.read(1, window=w).astype(np.float64)
                v = np.isfinite(s) & np.isfinite(c) & (s != nds) & (c != ndc)
                s2 = s * np.cos(th) + c * np.sin(th)          # sin(a + th)
                c2 = c * np.cos(th) - s * np.sin(th)          # cos(a + th)
                ds.write(np.where(v, s2, nds).astype(prof["dtype"]), 1, window=w)
                dc.write(np.where(v, c2, ndc).astype(prof["dtype"]), 1, window=w)
    print(f"  {out.name}: aspect rotated {deg} deg", flush=True)


def hillshade_variant(ch, dtm, out, az):
    """make_channels.py hillshade (Horn gradient, altitude 45, z 1, byte 1 + 254 cos, nodata 0, gdaldem edge rule) at azimuth az."""
    out.mkdir(parents=True, exist_ok=True)
    for n in ("slope", "aspect_sin", "aspect_cos", "roughness"):
        link(ch / f"{n}.tif", out / f"{n}.tif")
    dst = out / "hillshade.tif"
    if dst.exists():
        return
    zen, azm = np.radians(45.0), np.radians((360 - az + 90) % 360)
    with rasterio.open(dtm) as src, rasterio.open(ch / "hillshade.tif") as ref:
        H, W = src.height, src.width
        assert (ref.height, ref.width) == (H, W), "hillshade grid differs from the DTM"
        ex, ny = abs(src.transform.a), abs(src.transform.e)
        prof = ref.profile.copy(); prof.update(compress="lzw", BIGTIFF="IF_SAFER", dtype="uint8", nodata=0)
        ndiff = nboth = 0; maxdiff = 0
        with rasterio.open(dst, "w", **prof) as d:
            for r0, r1 in blocks(H):
                y0, y1 = max(r0 - 1, 0), min(r1 + 1, H)
                m = src.read(1, window=Window(0, y0, W, y1 - y0), masked=True)
                z = m.filled(np.nan).astype(np.float64)
                v = ~np.ma.getmaskarray(m) & np.isfinite(z)
                top = 1 if r0 == 0 else 0
                bot = 1 if r1 == H else 0
                z = np.pad(z, ((top, bot), (1, 1)), constant_values=np.nan)
                v = np.pad(v, ((top, bot), (1, 1)), constant_values=False)
                z = np.where(v, z, 0.0)
                a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
                dd, f = z[1:-1, :-2], z[1:-1, 2:]
                g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
                dx = ((c + 2 * f + i) - (a + 2 * dd + g)) / (8 * ex)
                dy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * ny)
                ok = minimum_filter(v.astype(np.uint8), size=3)[1:-1, 1:-1] > 0
                slope_r = np.arctan(np.hypot(dx, dy))
                cang = np.cos(zen) * np.cos(slope_r) + np.sin(zen) * np.sin(slope_r) * np.cos(azm - np.arctan2(dy, -dx))
                hs = np.where(cang <= 0, 1, np.rint(1 + 254 * cang)).clip(1, 255)
                hs = np.where(ok, hs, 0).astype(np.uint8)
                d.write(hs, 1, window=Window(0, r0, W, r1 - r0))
                if az == 315:
                    o = ref.read(1, window=Window(0, r0, W, r1 - r0))
                    both = (o > 0) & (hs > 0)
                    df = np.abs(o[both].astype(int) - hs[both].astype(int))
                    nboth += int(both.sum()); ndiff += int((df > 1).sum()); maxdiff = max(maxdiff, int(df.max()) if df.size else 0)
    msg = f"  {out.name}: hillshade recomputed at azimuth {az}"
    if az == 315:
        msg += f" | check against the original: {ndiff} of {nboth} valid px differ by more than 1 (max {maxdiff})"
    print(msg, flush=True)


def main():
    ch, dtm, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    root.mkdir(parents=True, exist_ok=True)
    plan = [("orig", lambda: None)]
    for k in range(1, 5):
        for sub in itertools.combinations("hsar", k):
            name = "mean_" + "".join(sub)
            plan.append((name, lambda s=sub, n=name: mean_variant(ch, root / n, s)))
    for deg in (90, 180):
        plan.append((f"aspect_rot{deg:03d}", lambda d=deg: aspect_variant(ch, root / f"aspect_rot{d:03d}", d)))
    for deg in (90, 180):
        plan.append((f"aspect_rot{deg:03d}_noh", lambda d=deg: aspect_variant(ch, root / f"aspect_rot{d:03d}_noh", d, noh=True)))
    for az in AZ:
        plan.append((f"hs_az{az:03d}", lambda a=az: hillshade_variant(ch, dtm, root / f"hs_az{a:03d}", a)))
    (root / "orig").mkdir(exist_ok=True)
    for n in FILES:
        link(ch / f"{n}.tif", root / "orig" / f"{n}.tif")
    for name, fn in plan:
        if ONLY and name not in ONLY:
            continue
        print(f"{name}", flush=True)
        fn()
    names = [n for n, _ in plan if all((root / n / f"{f}.tif").exists() for f in FILES)]
    (root / "variants.txt").write_text("\n".join(names) + "\n")
    print(f"{len(names)} complete variant folders under {root} (list in {root / 'variants.txt'})")


if __name__ == "__main__":
    main()
