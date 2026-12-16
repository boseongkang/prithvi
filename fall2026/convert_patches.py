"""Convert patch npz files to uncompressed .npy so training can memory map them.

Run from ~/Desktop/phrithvi/utah:
    python convert_patches.py ../profDEM/ground/patches_wgf_v5 patches_utahB
Writes <dir>/<split>_images.npy, _cert.npy, _appr.npy next to each <split>.npz.
Loads one array at a time (peak memory = one images array).
"""
import sys
from pathlib import Path
import numpy as np

for d in map(Path, sys.argv[1:]):
    for npz in sorted(d.glob("*.npz")):
        s = npz.stem
        z = np.load(npz)
        for key, name in (("mask_certain", "cert"), ("mask_approx", "appr"), ("mask_inferred", "inf"), ("images", "images")):
            if key not in z.files:
                continue
            out = d / f"{s}_{name}.npy"
            if out.exists():
                print("exists", out)
                continue
            a = z[key]
            np.save(out, a)
            print(f"{out}  {a.shape} {a.dtype}  {a.nbytes / 1e9:.2f} GB", flush=True)
            del a
