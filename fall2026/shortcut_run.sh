#!/bin/bash
# Track A shortcut tests (2026-10-19): score finished checkpoints on the input variants of channel_variants.py.
# For every experiment and variant: one full map inference (predict_region_v8.py, PATCH 512, normalization
# statistics from the ORIGINAL channel folder via STATS_DIR), then the area matched completeness at exactly 2%
# predicted area within 10 m (gc_class_recall.py, now also correctness and quality). Nothing is retrained.
# Results: <exp>/shortcut_<region>/<variant>_prob.tif and one line per (exp, variant) in shortcut_<region>.txt;
# shortcut_ledger.py turns that file into the ledger (delta per variant, seed spread, Shapley values, verdicts).
#
# Usage (server, <work dir>/utah, fault_env):
#     python channel_variants.py ../garlock_central/ch ../garlock_central/output_be.tif ../garlock_central/variants
#     nohup bash shortcut_run.sh gc exp_b3two_s42 exp_b3two_s43 exp_b3two_s44 > shortcut_gc.log 2>&1 &
#     python shortcut_ledger.py gc exp_b3two_s42 exp_b3two_s43 exp_b3two_s44
#   Utah C: python channel_variants.py pilot_c/ch pilot_c/output_be.tif pilot_c/variants ; bash shortcut_run.sh utahC ...
# Cost: one inference per variant per experiment (central Garlock box about 3 to 4 minutes, Utah C longer);
# 26 variants x 3 seeds on the box is an evening. ONLY="orig mean_h hs_az135" limits the variants.
# Disk: one float32 map per (variant, experiment); KEEP=0 deletes the variant maps after scoring (orig and the
# scores in shortcut_<region>.txt stay). Rerunning skips every (experiment, variant) that is already predicted and
# scored, so the script resumes after a disconnect (check_track_a.py first removes half written maps).
# Safe next to a training run only if the GPU has room; scoring runs under nice.
set -u
REGION=$1; shift
case $REGION in
  gc)    CH=../garlock_central/ch; VAR=../garlock_central/variants; DTM=../garlock_central/dtm_box.tif
         GPKG=../garlock_central/garlock_central_eval.gpkg; FIELD=eval; CLASSES="eval:pos,eval_age:hol_pos,eval_age:pleist_pos" ;;
  utahC) CH=pilot_c/ch; VAR=pilot_c/variants; DTM=pilot_c/output_be.tif
         GPKG=utah_ri280_10k.gpkg; FIELD=MappingConstraint; CLASSES="Well Constrained" ;;
  *) echo "region must be gc or utahC"; exit 1 ;;
esac
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
[ -f $VAR/variants.txt ] || { echo "missing $VAR/variants.txt (run channel_variants.py first)"; exit 1; }
VARS=${ONLY:-$(cat $VAR/variants.txt)}
echo "===== shortcut_run $REGION start $(date) | variants: $(echo $VARS | wc -w) | experiments: $*"
for d in "$@"; do
  [ -f $d/best.pth ] || { echo "$d: best.pth missing, skipped"; continue; }
  mkdir -p $d/shortcut_$REGION
  LIST=""
  for v in $VARS; do
    out=$d/shortcut_$REGION/${v}
    if [ -f ${out}_prob.tif ]; then
      # already predicted; skip the scoring too when its line is in shortcut_<region>.txt (resume after a disconnect)
      if grep -q "\] $d  *shortcut_$REGION/${v}_prob.tif " shortcut_$REGION.txt 2>/dev/null; then echo "$d $v: scored"; continue; fi
      echo "$d $v: exists"
    else
      echo "$d $v: predicting $(date +%H:%M)"
      STATS_DIR=$CH PATCH=512 VIT_SIZE=504 python predict_region_v8.py $VAR/$v $out $d/best.pth >> $d/shortcut_$REGION/predict.log 2>&1 \
        || { echo "$d $v: prediction FAILED (see $d/shortcut_$REGION/predict.log)"; continue; }
    fi
    LIST="$LIST${LIST:+,}shortcut_$REGION/${v}_prob.tif"
  done
  # one scorer process per experiment (the valid mask and the line rasters are built once), lines appended to shortcut_<region>.txt
  [ -n "$LIST" ] && DTM=$DTM GPKG=$GPKG FIELD=$FIELD CLASSES="$CLASSES" PROB=$LIST OUT=shortcut_$REGION.txt \
      nice -n 19 python gc_class_recall.py $d | grep within
  rm -f $d/shortcut_$REGION/*_bin.tif
  if [ "${KEEP:-1}" = 0 ]; then for v in $VARS; do [ $v = orig ] || rm -f $d/shortcut_$REGION/${v}_prob.tif; done; fi
done
echo "===== shortcut_run $REGION done $(date)"
