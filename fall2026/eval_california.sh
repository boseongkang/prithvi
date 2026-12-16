#!/bin/bash
# Score a checkpoint on the California TEST fault zones (never trained on): Hayward, Owens Valley, Elsinore.
# For the N largest (by GT length) test mosaics of each zone: full map prediction, eval_utah.py radii
# (1.5, 5, 10 m) and fn_audit.py "detected within 10 m" against CGS "Accurately Located" lines.
# Because CGS line positions are only about 10 m precise, the 10 m detection share is the number to read.
# Usage (server, <work dir>/utah, fault_env):
#     bash eval_california.sh exp_wide512_s42 [N per zone, default 2] [PATCH px, default from the exp name: 512 if it contains 512 else 256]
# Needs: ../california/patches_ca/ca_test_mosaics.csv (from make_patches_california.py), ../california/ot_ch, ../california/ot_mosaic
set -u
d=$1; N=${2:-2}
P=${3:-$([[ "$d" == *512* ]] && echo 512 || echo 256)}
V=$([ "$P" = 512 ] && echo 504 || echo 252)
CA=../california
LIST=${LIST:-$CA/patches_ca/ca_test_mosaics.csv}
TU=$(python -c "import json; r=json.load(open('$d/test_results.json')); print(round(r.get('threshold_utah', r['best_threshold']), 2))")
echo "== $d | PATCH $P VIT $V | threshold $TU | $N mosaics per zone"
python - "$LIST" "$N" <<'PY' > $d/ca_eval_list.txt
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]))); n = int(sys.argv[2]); seen = {}
for r in sorted(rows, key=lambda r: -float(r["gt_km"])):
    if seen.get(r["zone"], 0) < n:
        seen[r["zone"]] = seen.get(r["zone"], 0) + 1; print(r["mosaic"], r["zone"].replace(" ", "_"), r["gt_km"])
PY
while read m zone km; do
  [ -f $d/ca_${m}_prob.tif ] || PATCH=$P VIT_SIZE=$V python predict_region_v8.py $CA/ot_ch/$m $d/ca_$m $d/best.pth >> $d/predict_ca.log 2>&1
  FIELD=LINE_TYPE VALUE="Accurately Located" python eval_utah.py $d/ca_${m}_prob.tif $CA/ot_mosaic/$m.tif $CA/cgs_ap_traces.gpkg $TU > $d/ev_ca_$m.txt 2>&1
  FIELD=LINE_TYPE VALUE="Accurately Located" DTM=$CA/ot_mosaic/$m.tif GPKG=$CA/cgs_ap_traces.gpkg PROB=ca_${m}_prob.tif TAG=ca_$m T=$TU \
    python fn_audit.py $d > $d/fn_ca_$m.txt 2>&1
  det=$(grep -o "detected within 10 m: [0-9.]*%" $d/fn_ca_$m.txt | grep -o "[0-9.]*%")
  f10=$(grep "r=20 px" $d/ev_ca_$m.txt | sed 's/  */ /g')
  echo "$m | $zone | GT $km km | detected 10 m: $det | 10 m radius:$f10"
done < $d/ca_eval_list.txt | tee $d/ca_eval.txt
python - $d <<'PY' | tee -a queue_summary.txt
import re, sys
d = sys.argv[1]; z = {}
for line in open(f"{d}/ca_eval.txt"):
    m = re.match(r"(\S+) \| (\S+) \| GT ([\d.]+) km \| detected 10 m: ([\d.]+)%", line)
    if m:
        zone, km, det = m.group(2), float(m.group(3)), float(m.group(4))
        a = z.setdefault(zone, [0.0, 0.0]); a[0] += km; a[1] += det * km
s = " | ".join(f"{k} {v[1] / v[0]:.1f}% ({v[0]:.0f} km)" for k, v in z.items() if v[0] > 0)
print(f"{d} | CA test, detected within 10 m (length weighted): {s}")
PY
