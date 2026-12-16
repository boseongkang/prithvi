#!/bin/bash
# Per view ledger (2026-10-19): does the model give the same completeness when the whole terrain is rotated or
# flipped (all channels, aspect vectors transformed, prediction mapped back)? That is the training augmentation
# (AUG_ASPECT=1), so a model that reads the absolute facing direction would fail on the rotated views, while the
# aspect only rotation of channel_variants.py fails for any model that uses aspect consistently with the slope field.
# 8 views = 8 inferences per experiment and region; k0f0 is the plain pass (same numbers as orig).
# Usage (server, <work dir>/utah, fault_env):
#     bash view_test.sh gc exp_b3two_s42 exp_b3two_s43 exp_b3two_s44 ; bash view_test.sh utahC ...
# Lines go to view_<region>.txt; the table at the end lists completeness per view with mean and spread.
set -u
REGION=$1; shift
case $REGION in
  gc)    CH=../garlock_central/ch; DTM=../garlock_central/dtm_box.tif; GPKG=../garlock_central/garlock_central_eval.gpkg
         FIELD=eval; CLASSES="eval:pos,eval_age:hol_pos,eval_age:pleist_pos" ;;
  utahC) CH=pilot_c/ch; DTM=pilot_c/output_be.tif; GPKG=utah_ri280_10k.gpkg; FIELD=MappingConstraint; CLASSES="Well Constrained" ;;
  *) echo "region must be gc or utahC"; exit 1 ;;
esac
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
grep -q "^VIEW = " predict_region_v8.py || { echo "predict_region_v8.py has no VIEW option (apply the 2026-10-19 file)"; exit 1; }
for d in "$@"; do
  [ -f $d/best.pth ] || { echo "$d: best.pth missing, skipped"; continue; }
  mkdir -p $d/view_$REGION
  LIST=""
  for k in 0 1 2 3; do for f in 0 1; do
    out=$d/view_$REGION/k${k}f${f}
    if [ ! -f ${out}_prob.tif ]; then
      echo "$d view k$k f$f: predicting $(date +%H:%M)"
      VIEW=$k,$f PATCH=512 VIT_SIZE=504 python predict_region_v8.py $CH $out $d/best.pth >> $d/view_$REGION/predict.log 2>&1 \
        || { echo "$d view k$k f$f: prediction FAILED (see $d/view_$REGION/predict.log)"; continue; }
    fi
    LIST="$LIST${LIST:+,}view_$REGION/k${k}f${f}_prob.tif"
  done; done
  [ -n "$LIST" ] && DTM=$DTM GPKG=$GPKG FIELD=$FIELD CLASSES="$CLASSES" PROB=$LIST OUT=view_$REGION.txt \
      nice -n 19 python gc_class_recall.py $d | grep within
  rm -f $d/view_$REGION/*_bin.tif
done
python - "$REGION" "$@" <<'PY'
import re, sys
from pathlib import Path
R, exps = sys.argv[1], sys.argv[2:]
val = {}
for l in open(f"view_{R}.txt"):
    m = re.match(r"\[\S+ area [\d.]+%\] (\S+)\s+view_\w+/(k\df\d)_prob\.tif .*?within \d+ m: .+? ([\d.]+)%", l)
    if m:
        val[(m.group(1), m.group(2))] = float(m.group(3))
views = [f"k{k}f{f}" for k in range(4) for f in (0, 1)]
print(f"\nper view completeness ({R}, first class, 2% area, 10 m); k = rot90 steps, f = left right flip; k0f0 = plain pass")
print(f"{'experiment':16s} " + " ".join(f"{v:>6s}" for v in views) + "   mean   min..max")
for e in exps:
    vs = [val.get((e, v)) for v in views]
    ok = [v for v in vs if v is not None]
    if ok:
        print(f"{e:16s} " + " ".join(f"{v:6.1f}" if v is not None else "   n/a" for v in vs)
              + f" {sum(ok) / len(ok):6.1f}   {min(ok):.1f}..{max(ok):.1f}")
PY
