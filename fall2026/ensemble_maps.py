"""Seed ensemble without training: average the saved probability maps of several finished experiments (same
architecture, different seeds) into a new experiment folder, so b1_extra.sh can score the ensemble like a model.
Seed to seed spread of a single U-Net is 3 to 9 points on the held out regions (B2, 2026-10-13), so averaging the
maps is the cheapest variance reduction available; it is also the simplest form of the late fusion planned for 1C.

Writes exp_<name>/{utahC,utahB,gc,ca_<mosaic>}_prob.tif (mean of the inputs that exist in every source) plus the
marker files b1_extra.sh / eval_garlock_central.sh expect (test_results.json copied from the first source,
ca_eval_list.txt, empty ca_eval.txt and best.pth; prediction is skipped because the maps already exist).

Usage (server, <work dir>/utah, fault_env):
    python ensemble_maps.py ens_unet3 exp_b2unet_s42 exp_b2unet_s43 exp_b2unet_s44
    bash b1_extra.sh exp_ens_unet3 exp_b2unet_s42 exp_b2unet_s43 exp_b2unet_s44
MODE=rank (2026-10-20): every map is first replaced by its percentile rank over the region (65,536 bin CDF), then
averaged. The plain mean weights a seed by its probability scale: b5nohs_s42 put 0.12% of the area above its
threshold while s43 put 3.4%, so s42 (the best seed on the box) barely counted in exp_ens_nohs3. The area matched
scorer only uses ranks, so rank averaging gives every seed the same weight without changing single model scores.
    MODE=rank python ensemble_maps.py ens_nohs3r exp_b5nohs_s42 exp_b5nohs_s43 exp_b5nohs_s44
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import rasterio

MODE = os.environ.get("MODE", "mean")
assert MODE in ("mean", "rank"), "MODE must be mean or rank"
BINS = 65536


def rank_map(a):
    """percentile rank of every pixel over the whole map, in [0, 1]; ties within a bin share a rank."""
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros_like(a, dtype=np.float32)
    idx = np.minimum(((a - lo) / (hi - lo) * BINS).astype(np.int64), BINS - 1)
    cdf = np.bincount(idx.ravel(), minlength=BINS).cumsum().astype(np.float64)
    cdf = ((cdf - cdf[0]) / max(cdf[-1] - cdf[0], 1)).astype(np.float32)      # rank of the lowest bin 0, highest 1
    return cdf[idx]


name, srcs = sys.argv[1], [Path(p) for p in sys.argv[2:]]
assert len(srcs) >= 2, "give at least two source experiments"
out = Path(f"exp_{name}"); out.mkdir(exist_ok=True)
lst = srcs[0] / "ca_eval_list.txt"
names = ["utahC_prob.tif", "utahB_prob.tif", "gc_prob.tif"]
if lst.exists():
    names += [f"ca_{l.split()[0]}_prob.tif" for l in open(lst) if l.strip()]
    shutil.copy(lst, out / "ca_eval_list.txt")
for fn in names:
    paths = [s / fn for s in srcs]
    if not all(p.exists() for p in paths):
        print(f"{fn}: missing in {[str(p) for p in paths if not p.exists()]}, skipped"); continue
    acc = None
    for p in paths:
        with rasterio.open(p) as r:
            a = r.read(1).astype(np.float32)
            if MODE == "rank":
                a = rank_map(a)
            if acc is None:
                acc, prof = a, r.profile.copy()
            else:
                assert a.shape == acc.shape, f"{p}: grid differs"
                acc += a
    acc /= len(paths)
    prof.update(dtype="float32", count=1, compress="lzw")
    with rasterio.open(out / fn, "w", **prof) as d:
        d.write(acc, 1)
    print(f"{fn}: {MODE} mean of {len(paths)} maps -> {out / fn}", flush=True)
shutil.copy(srcs[0] / "test_results.json", out / "test_results.json")
(out / "ca_eval.txt").touch(); (out / "best.pth").touch()
print(f"done -> {out} (sources: {', '.join(str(s) for s in srcs)})")
