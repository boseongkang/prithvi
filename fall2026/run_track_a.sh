#!/bin/bash
# Track A, shortcut diagnostics (2026-10-19): does the model respond to fault scarps or to something cheaper?
# No training. Everything is inference on altered inputs plus analyses of maps that already exist.
#   1. channel_variants.py      input variants for the central Garlock box and Utah C
#   2. shortcut_run.sh          b3two seeds 42..44 scored on every variant (about 26 inferences per seed per region)
#   3. slope_break_baseline.py  the no learning rule (|profile curvature| top 2%) scored with the same metric
#   4. slope_strata.py          where the 2% budget and the false positives sit by slope bin (ens_mix6 and the seeds)
#   5. predict_region_v8.py TTA=1   8 view mean and the view disagreement map for seed 42
#   6. shortcut_ledger.py       the ledger per region (delta per variant, seed sd, Shapley values, verdicts)
# Pre registered rule (analysis_2026-10-18): |delta| >= max(3 pp, 2 x seed sd) and the same sign in 2 of the
# held out regions (central Garlock box, Utah C; CA per mosaic later) -> the model depends on that input.
# Needs: gc_class_recall.py and predict_region_v8.py of 2026-10-19 (correctness columns, TTA), the b3two seeds and
# exp_ens_mix6 finished. Run from <work dir>/utah with fault_env active:
#     nohup bash run_track_a.sh > track_a.log 2>&1 &
# Order: the box first (small, 1 to 2 hours), then Utah C (larger). Each step skips what already exists.
set -u
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
grep -q CORR_M gc_class_recall.py || { echo "gc_class_recall.py is the old one (no correctness); apply the 2026-10-19 file"; exit 1; }
grep -q "TTA = " predict_region_v8.py || { echo "predict_region_v8.py is the old one (no TTA); apply the 2026-10-19 file"; exit 1; }
SEEDS="exp_b3two_s42 exp_b3two_s43 exp_b3two_s44"
for d in $SEEDS exp_ens_mix6; do [ -f $d/gc_prob.tif ] && [ -f $d/utahC_prob.tif ] || { echo "$d: gc_prob.tif or utahC_prob.tif missing"; exit 1; }; done
GC=../garlock_central
echo "===== track A start $(date)"

# ---- central Garlock box ----
[ -f $GC/variants/variants.txt ] || python channel_variants.py $GC/ch $GC/output_be.tif $GC/variants || exit 1
bash shortcut_run.sh gc $SEEDS
[ -f exp_slopebreak_4/gc_prob.tif ] || python slope_break_baseline.py $GC/dtm_box.tif gc_prob.tif 1,2,4
bash eval_garlock_central.sh exp_slopebreak_1 exp_slopebreak_2 exp_slopebreak_4 | grep within
OUT=slope_strata_gc.txt nice -n 19 python slope_strata.py exp_ens_mix6 $SEEDS exp_slopebreak_2
d=exp_b3two_s42
[ -f $d/gc_tta_prob.tif ] || TTA=1 PATCH=512 VIT_SIZE=504 python predict_region_v8.py $GC/ch $d/gc_tta $d/best.pth >> $d/predict_tta.log 2>&1
PROB=gc_prob.tif,gc_tta_prob.tif OUT=gc_eval.txt nice -n 19 python gc_class_recall.py $d | grep within
python shortcut_ledger.py gc $SEEDS | tee shortcut_ledger_gc.txt
echo "===== box done $(date)"

# ---- Utah C ----
[ -f pilot_c/variants/variants.txt ] || python channel_variants.py pilot_c/ch pilot_c/output_be.tif pilot_c/variants || exit 1
bash shortcut_run.sh utahC $SEEDS
[ -f exp_slopebreak_4/utahC_prob.tif ] || python slope_break_baseline.py pilot_c/output_be.tif utahC_prob.tif 1,2,4
DTM=pilot_c/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" PROB=utahC_prob.tif OUT=utah_fast.txt \
  nice -n 19 python gc_class_recall.py exp_slopebreak_1 exp_slopebreak_2 exp_slopebreak_4 | grep within
DTM=pilot_c/output_be.tif SLOPE=pilot_c/ch/slope.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
  PROB=utahC_prob.tif OUT=slope_strata_utahC.txt nice -n 19 python slope_strata.py exp_ens_mix6 $SEEDS exp_slopebreak_2
[ -f $d/utahC_tta_prob.tif ] || TTA=1 PATCH=512 VIT_SIZE=504 python predict_region_v8.py pilot_c/ch $d/utahC_tta $d/best.pth >> $d/predict_tta.log 2>&1
DTM=pilot_c/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" PROB=utahC_prob.tif,utahC_tta_prob.tif \
  OUT=utah_fast.txt nice -n 19 python gc_class_recall.py $d | grep within
python shortcut_ledger.py utahC $SEEDS | tee shortcut_ledger_utahC.txt
echo "===== track A done $(date)"
