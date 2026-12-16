#!/bin/bash
# Label position check of CGS "Accurately Located" traces on every mosaic in ot_mosaic/.
# Same method as the Utah RI-280 check (label_quality.py): stacked perpendicular profiles,
# control pseudo lines shifted 60 m to each side.
# Run from <work dir>/california (label_quality.py copied here), fault_env active:
#     nohup bash cgs_label_quality.sh > cgs_lq.log 2>&1 &
mkdir -p lq
for t in ot_mosaic/*.tif; do
  n=$(basename $t .tif)
  [ -f lq/${n}_lines.csv ] && continue
  echo "== $n"
  FIELD=LINE_TYPE VALUE="Accurately Located" python label_quality.py $t cgs_ap_traces.gpkg lq/$n 2>&1 | grep -v Warning
done
python - <<'PY'
import glob, pandas as pd
import os
fs = [f for f in glob.glob("lq/*_lines.csv") if os.path.getsize(f) > 5]   # empty file = no line long enough
df = pd.concat([pd.read_csv(f).assign(mosaic=f.split("/")[-1][:-10]) for f in fs], ignore_index=True)
df.to_csv("lq_all_lines.csv", index=False)
lab, con = df[df.kind == "label"], df[df.kind == "control"]
def q(x):
    x = x.dropna(); return f"median {x.median():6.1f}  p25 {x.quantile(.25):6.1f}  p75 {x.quantile(.75):6.1f}  (n={len(x)})"
print(f"mosaics {len(fs)}, label lines {len(lab)}, control {len(con)}")
print(f"feature found: label {100*lab.feature.mean():.1f}%  control {100*con.feature.mean():.1f}%  "
      f"(by length, label {100*lab.length_m[lab.feature].sum()/lab.length_m.sum():.1f}%)")
f, fc = lab[lab.feature], con[con.feature]
print("|offset_m| label  :", q(f.offset_m.abs()))
print("|offset_m| control:", q(fc.offset_m.abs()))
print("scatter_m  label  :", q(f.scatter_m))
print("scatter_m  control:", q(fc.scatter_m))
PY
