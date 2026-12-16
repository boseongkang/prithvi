"""Label noise ceiling: the best score a PERFECT model could get against our labels.

toe_offset.py measures, at stations along every mapped line, the distance t (m) from the label to the nearest
concave slope break (the scarp toe). If the toe is where the scarp really is, a model that finds the toe
exactly is scored against the label, so its buffered recall at radius r cannot exceed the share of stations
with |t| <= r. Two versions:
  raw       |t|                      ceiling if the model learns the TOE (physics)
  residual  |t - median t of line|   ceiling if the model learns the LABEL habit (a line drawn consistently
                                     2 m above the toe is learnable; only the scatter is not)
The control rows (profiles shifted 100 m away from any line) show how often a break is found by chance.

Usage (server, <work dir>/utah, fault_env):
    python toe_offset.py pilot_c/output_be.tif utah_ri280_10k.gpkg utahC_well      # once, writes utahC_well_toe_stations.csv
    python label_ceiling.py utahC_well_toe_stations.csv
"""
import sys

import numpy as np
import pandas as pd

GMIN, CMIN = 0.5, 0.05                   # same station filter as toe_offset.py
RADII = [1.5, 2.5, 5.0, 10.0, 15.0]

df = pd.read_csv(sys.argv[1])
df["ok"] = (df.c >= CMIN) & (df.gain >= GMIN)
lab = df[(df.kind == "label") & df.ok].copy()
ctl = df[(df.kind == "control") & df.ok].copy()
n_lab_all = int((df.kind == "label").sum())
print(f"label stations {n_lab_all}, with a clear break {len(lab)} ({100 * len(lab) / max(n_lab_all, 1):.0f}%); "
      f"control stations with a break {len(ctl)} of {int((df.kind == 'control').sum())}")
med = lab.groupby("id").t.transform("median")
cnt = lab.groupby("id").t.transform("size")
lab["res"] = lab.t - med
lab_res = lab[cnt >= 5]
print(f"signed offset median {lab.t.median():+.1f} m (+ = label on the upslope side of the toe)")
print(f"\n{'radius':>7s} {'raw |t| <= r':>14s} {'residual <= r':>14s} {'control <= r':>14s}   meaning")
for r in RADII:
    a = 100 * (lab.t.abs() <= r).mean()
    b = 100 * (lab_res.res.abs() <= r).mean()
    c = 100 * (ctl.t.abs() <= r).mean()
    note = {1.5: "bF1 metric radius", 10.0: "fn_audit 'detected within 10 m'"}.get(r, "")
    print(f"{r:5.1f} m {a:13.1f}% {b:13.1f}% {c:13.1f}%   {note}")
print("\nreading: 'residual' is the ceiling of buffered recall (and about of bF1) at that radius; if the"
      " ceiling at 1.5 m is far below 100%, the 1.5 m score mostly measures label error, not the model.")
