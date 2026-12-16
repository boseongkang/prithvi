"""Compare models on Utah C at the SAME predicted area (same false positive budget) instead of at
each model's own threshold. For every experiment: find the threshold whose predicted area on the
valid part of the map equals AREA percent, then run fn_audit.py at that threshold and report the
10 m detection share. Reads <exp>/utahC_prob.tif; needs pilot_c/output_be.tif for the valid mask.

Usage (server, <work dir>/utah, fault_env):
    python area_match.py exp_wide_s42 exp_wideq_s42 exp_wide512_s42
Env: AREA (percent of valid pixels predicted as fault, default 2.0), PROB (file name, default utahC_prob.tif),
     DTM (default pilot_c/output_be.tif)
"""
import os
import re
import subprocess
import sys

import numpy as np
import rasterio

AREA = float(os.environ.get("AREA", "2.0"))
PROB = os.environ.get("PROB", "utahC_prob.tif")
DTM = os.environ.get("DTM", "pilot_c/output_be.tif")

with rasterio.open(DTM) as r:
    z = r.read(1, masked=True)
valid = ~np.ma.getmaskarray(z) & np.isfinite(z.filled(np.nan))
del z
print(f"target predicted area {AREA}% of {int(valid.sum())} valid pixels")
for exp in sys.argv[1:]:
    if not os.path.exists(f"{exp}/{PROB}"):
        print(f"{exp:22s} {PROB} missing, skipped", flush=True)
        continue
    with rasterio.open(f"{exp}/{PROB}") as r:
        p = r.read(1).astype(np.float32)
    pv = p[valid]
    t = float(np.quantile(pv, 1 - AREA / 100))
    t = round(t, 3)
    area = 100 * float((pv > t).mean())
    env = dict(os.environ, T=str(t), TAG=f"{os.environ.get('TAG', '')}area{AREA:g}", DTM=DTM, PROB=PROB)
    out = subprocess.run([sys.executable, "fn_audit.py", exp], env=env, capture_output=True, text=True).stdout
    m = re.search(r"detected within 10 m: ([\d.]+)%", out)
    det = m.group(1) if m else "?"
    line = f"{exp:22s} {PROB} T {t:.3f} | predicted area {area:.2f}% | detected within 10 m: {det}%"
    print(line, flush=True)
    with open("area_match.txt", "a") as fh:
        fh.write(line + "\n")
