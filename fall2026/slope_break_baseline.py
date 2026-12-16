"""Slope break baseline (Track A, 2026-10-19): a rule with no learning that marks the strongest slope breaks.

Score = |second derivative of the smoothed elevation along the downslope direction|, i.e. the profile curvature
strength (p^2 r + 2 p q s + q^2 t) / (p^2 + q^2 + eps) with p, q the first and r, s, t the second Gaussian
derivatives at scale SIGMA metres (eps = tan(2 deg)^2 keeps flat ground from blowing up). A scarp gives a convex
crest and a concave toe, both large in absolute value. Pixels within 4 sigma of nodata or of the raster edge get 0
(the filled nodata makes an artificial break there). Written as a float32 "probability" map in the layout the
area matched scorer expects, so the same 2% rule and the same 10 m completeness apply:
    exp_slopebreak_<sigma>/<name>      (one folder per scale, scored like a model)
Reading: if a U-Net does not beat this rule on a region, it has not learned more than "steep slope changes here".

Usage (server, <work dir>/utah, fault_env):
    python slope_break_baseline.py ../garlock_central/dtm_box.tif gc_prob.tif 1,2,4
    bash eval_garlock_central.sh exp_slopebreak_1 exp_slopebreak_2 exp_slopebreak_4
    python slope_break_baseline.py pilot_c/output_be.tif utahC_prob.tif 1,2,4
    DTM=pilot_c/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" PROB=utahC_prob.tif \\
        OUT=utah_fast.txt python gc_class_recall.py exp_slopebreak_1 exp_slopebreak_2 exp_slopebreak_4
Env: BLOCK rows per block (4000; blocks overlap by 8 sigma so the result is seamless).
"""
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter, maximum_filter

BLOCK = int(os.environ.get("BLOCK", "4000"))
EPS = float(np.tan(np.radians(2.0)) ** 2)


def curvature_strength(z, sigma_px, px):
    """Gaussian smoothing, then central differences (scipy's order > 0 Gaussian kernels are not zero sum after
    truncation, so a 1000 m elevation offset leaked into the second derivative as a constant 0.04). Units: 1/m."""
    zs = gaussian_filter(z - float(np.median(z)), sigma_px, mode="nearest")
    q, p = np.gradient(zs, px)                     # d/dy (rows), d/dx (cols)
    s, r = np.gradient(p, px)                      # d2/dxdy, d2/dx2
    t, _ = np.gradient(q, px)                      # d2/dy2
    return np.abs(p * p * r + 2 * p * q * s + q * q * t) / (p * p + q * q + EPS)


def main():
    dtm, name, sigmas = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(",")]
    with rasterio.open(dtm) as src:
        H, W = src.height, src.width
        px = abs(src.transform.a)
        prof = src.profile.copy()
        prof.update(driver="GTiff", dtype="float32", count=1, compress="lzw", nodata=None, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        outs = {}
        for sg in sigmas:
            d = Path(f"exp_slopebreak_{sg:g}"); d.mkdir(exist_ok=True)
            (d / "best.pth").touch(); (d / "ca_eval.txt").touch()
            if not (d / "test_results.json").exists():
                (d / "test_results.json").write_text('{"best_threshold": 0.5, "config": {"arch": "slope_break", "sigma_m": %g, "vit_size": 504}}' % sg)
            outs[sg] = rasterio.open(d / name, "w", **prof)
        halo = int(np.ceil(8 * max(sigmas) / px))
        for r0 in range(0, H, BLOCK):
            r1 = min(r0 + BLOCK, H)
            y0, y1 = max(r0 - halo, 0), min(r1 + halo, H)
            m = src.read(1, window=Window(0, y0, W, y1 - y0), masked=True)
            z = m.filled(np.nan).astype(np.float32)
            v = ~np.ma.getmaskarray(m) & np.isfinite(z)
            if v.any():
                z = np.where(v, z, float(np.nanmedian(z[v])))     # fill nodata with the block median so the filters stay finite
            else:
                z = np.zeros_like(z)
            for sg in sigmas:
                c = curvature_strength(z, sg / px, px)
                k = int(np.ceil(4 * sg / px))
                bad = ~v
                bad[:, :k] = True; bad[:, -k:] = True                 # raster edge (the block halo covers the row direction)
                if y0 == 0:
                    bad[:k, :] = True
                if y1 == H:
                    bad[-k:, :] = True
                bad = maximum_filter(bad.astype(np.uint8), size=2 * k + 1) > 0
                c = np.where(bad, 0.0, c).astype(np.float32)
                outs[sg].write(c[r0 - y0:r1 - y0], 1, window=Window(0, r0, W, r1 - r0))
            print(f"rows {r0}..{r1} of {H}", flush=True)
        for sg, d in outs.items():
            d.close()
            print(f"exp_slopebreak_{sg:g}/{name}: |profile curvature| at sigma {sg:g} m", flush=True)


if __name__ == "__main__":
    main()
