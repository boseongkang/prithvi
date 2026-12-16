#!/bin/bash
# Label position check of CGS "Accurately Located" traces with the method adopted on 2026-09-30
# (toe_offset.py: hinge model, slope break within +/-25 m, controls shifted 100 m),
# so the numbers compare directly with the other label sources (Utah Well Constrained and the expert mapping).
# Run from <work dir>/california (toe_offset.py and label_quality.py here), fault_env active:
#     nohup bash cgs_toe_offset.sh > cgs_toe.log 2>&1 &
mkdir -p toe
for t in ot_mosaic/*.tif; do
  n=$(basename $t .tif)
  [ -f toe/${n}.done ] && continue
  echo "== $n"
  python toe_offset.py $t cgs_ap_traces.gpkg toe/$n LINE_TYPE "Accurately Located" 2>&1 | grep -v Warning
  touch toe/${n}.done
done
python - <<'PY'
import glob, os
import numpy as np, pandas as pd
fs = [f for f in glob.glob("toe/*_toe_stations.csv") if os.path.getsize(f) > 5]
df = pd.concat([pd.read_csv(f).assign(mosaic=os.path.basename(f)[:-17]) for f in fs], ignore_index=True)
df["ok"] = (df.c >= 0.05) & (df.gain >= 0.5)
df.to_csv("toe_all_stations.csv", index=False)
print(f"mosaics {len(fs)} | stations label {int((df.kind == 'label').sum())} control {int((df.kind == 'control').sum())}")
for kind in ("label", "control"):
    d = df[df.kind == kind]; a = d[d.ok].t.abs()
    print(f"{kind:7s} clear break {100 * d.ok.mean():5.1f}% | |t| median {a.median():5.1f} m | "
          f"<=2.5 m {100 * (a <= 2.5).mean():5.1f}% <=5 m {100 * (a <= 5).mean():5.1f}% <=10 m {100 * (a <= 10).mean():5.1f}% | "
          f"signed median {d[d.ok].t.median():+5.1f}")
lab = df[(df.kind == "label") & df.ok]
per = lab.groupby(["mosaic", "id"]).t.agg(n="size", med="median",
                                         mad=lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))
per = per[per.n >= 5]
print(f"lines with >=5 clear stations: {len(per)} | per line scatter median {per['mad'].median():.1f} m")
print("reference (2026-09-30, same method), clear break % (control) / |t| median / <=10 m:")
print("  Utah Well 62.3 (41.3) / 5.5 / 77.6")
PY
