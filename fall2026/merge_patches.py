"""Merge two or more patch folders into one (train and val), so train_dino_next.py can read
Utah + California as a single UTAH_DIR without code changes.

Usage (server, <work dir>/utah, fault_env):
    python merge_patches.py patches_utahW_ca patches_utahW ../california/patches_ca
Images are written as float16 (same as to_fp16.py). cert and appr are concatenated as uint8.
patches.csv of each source is concatenated with a "source" column when present.
All sources must have the same PATCH size.
Env: VAL_ALL, MAX_PER_SOURCE (see below),
     SRC_IDS   comma separated source id written to <split>_src.npy per source (default: its position, 0, 1, ...).
               Use SRC_IDS=0,0 when the second source also has precise labels (e.g. the central Garlock patches),
               so train_dino_next.py does not count it as "coarse".
     EXCLUDE   "<source position>:<npy of train indices to leave out>[;...]", applied before MAX_PER_SOURCE sampling,
               e.g. EXCLUDE=1:../california/patches_ca_p512/exclude_gc.npy drops the California patches that
               overlap the central Garlock test block.
<split>_inf.npy (ignore band, make_patches_garlock_central.py WEAK=ignore) is carried when any source has it
(zeros for the others).
"""
import csv
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1]); srcs = [Path(p) for p in sys.argv[2:]]


class _Sub:
    """view of a memmap restricted to sorted indices (len, slicing, shape)"""
    def __init__(self, a, ix):
        self.a, self.ix = a, ix
        self.shape = (len(ix),) + a.shape[1:]

    def __len__(self):
        return len(self.ix)

    def __getitem__(self, sl):
        return self.a[self.ix[sl]]
out.mkdir(parents=True, exist_ok=True)
import os
# val comes only from the FIRST source by default (Utah), so checkpoint selection and threshold_utah stay
# comparable with earlier runs. VAL_ALL=1 merges val from every source.
VAL_ALL = os.environ.get("VAL_ALL", "0") == "1"
# MAX_PER_SOURCE: comma separated cap of TRAIN patches per source (0 = all), random subset with seed 0,
# e.g. MAX_PER_SOURCE=0,4000 keeps all Utah and 4000 California patches.
CAPS = [int(v) for v in os.environ.get("MAX_PER_SOURCE", "").split(",") if v.strip()]
SRC_IDS = [int(v) for v in os.environ.get("SRC_IDS", "").split(",") if v.strip()]
EXCL = {}
for item in [e for e in os.environ.get("EXCLUDE", "").split(";") if e.strip()]:
    k, path = item.split(":", 1)
    EXCL[int(k)] = np.unique(np.load(path).astype(np.int64))


def pick(split, i, n):
    keep = np.arange(n)
    if split == "train" and i in EXCL:
        keep = np.setdiff1d(keep, EXCL[i])
        print(f"source {i}: excluded {n - len(keep)} of {n} train patches ({os.environ['EXCLUDE']})")
    if split != "train" or i >= len(CAPS) or CAPS[i] <= 0 or CAPS[i] >= len(keep):
        return keep
    return np.sort(np.random.default_rng(0).choice(keep, CAPS[i], replace=False))


for split in ("train", "val"):
    use = srcs if (split == "train" or VAL_ALL) else srcs[:1]
    use = [s for s in use if (s / f"{split}_images.npy").exists()]
    raw = [np.load(s / f"{split}_images.npy", mmap_mode="r") for s in use]
    idxs = [pick(split, srcs.index(s), len(r)) for s, r in zip(use, raw)]
    ims = [r if len(ix) == len(r) else _Sub(r, ix) for r, ix in zip(raw, idxs)]
    if not ims:
        continue
    shape = ims[0].shape[1:]
    assert all(i.shape[1:] == shape for i in ims), [i.shape for i in ims]
    n = sum(len(i) for i in ims)
    dst = np.lib.format.open_memmap(out / f"{split}_images.npy", mode="w+", dtype=np.float16, shape=(n,) + shape)
    k = 0
    for i in ims:
        for a in range(0, len(i), 512):
            b = min(a + 512, len(i))
            dst[k + a:k + b] = i[a:b].astype(np.float16)
        k += len(i)
    dst.flush(); del dst
    for name in ("cert", "appr"):
        parts = [np.load(s / f"{split}_{name}.npy", mmap_mode="r")[ix] for s, ix in zip(use, idxs)]
        np.save(out / f"{split}_{name}.npy", np.concatenate(parts))
    if any((s / f"{split}_inf.npy").exists() for s in use):
        parts = [np.load(s / f"{split}_inf.npy", mmap_mode="r")[ix] if (s / f"{split}_inf.npy").exists()
                 else np.zeros((len(ix),) + shape[1:], np.uint8) for s, ix in zip(use, idxs)]
        np.save(out / f"{split}_inf.npy", np.concatenate(parts))
    # source id per patch (default = position, 0 = first source); train_dino_next.py treats src > 0 as coarse labels
    sid = [SRC_IDS[srcs.index(s)] if srcs.index(s) < len(SRC_IDS) else srcs.index(s) for s in use]
    np.save(out / f"{split}_src.npy", np.concatenate([np.full(len(i), d, np.uint8) for d, i in zip(sid, ims)]))
    print(f"{split}: {n} patches from {[len(i) for i in ims]}")
rows, header = [], None
for s in srcs:
    p = s / "patches.csv"
    if not p.exists():
        continue
    with open(p) as fh:
        r = csv.reader(fh); h = next(r)
        header = header or h + ["source"]
        rows += [row + [s.name] for row in r]
if header:
    with open(out / "patches.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
print(f"done -> {out}")
