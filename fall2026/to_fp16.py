"""Write a float16 copy of a patch images .npy (half the size, so it can stay in the page cache).
The training scripts read images with np.array(..., dtype=np.float32), so a float16 file is used as is.
Values are in [0, 1]; float16 keeps about 3 decimal digits there.

Usage (server): python to_fp16.py patches_utahW/train_images.npy patches_utahW/val_images.npy
Each file is replaced by its float16 version (written to <name>.f16 first, then renamed).
"""
import os
import sys

import numpy as np

for path in sys.argv[1:]:
    src = np.load(path, mmap_mode="r")
    if src.dtype == np.float16:
        print(path, "already float16"); continue
    tmp = path + ".f16"
    dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=src.shape)
    step = 512
    for i in range(0, len(src), step):
        dst[i:i + step] = src[i:i + step].astype(np.float16)
    dst.flush(); del dst
    err = float(np.abs(np.load(tmp, mmap_mode="r")[:256].astype(np.float32) - src[:256]).max())
    del src
    os.replace(tmp, path)
    print(f"{path}: float16, max abs rounding error on first 256 patches {err:.2e}", flush=True)
