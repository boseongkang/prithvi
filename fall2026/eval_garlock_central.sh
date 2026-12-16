#!/bin/bash
# Score checkpoints on the central Garlock block (unpublished expert mapping, not distributed).
# Same metric as Utah C: threshold chosen so the predicted area is AREA % of the valid pixels of DTM, then the
# share of line length with a prediction within 10 m (gc_class_recall.py, one pass for every line class of
# prep_garlock_central.py at that same threshold):
#   pos (Holocene certain + certain but approximate) is the main number;
#   pleist_certain and the weak classes answer whether the model responds to older or less certain scarps too.
# DTM selects the region: dtm_box.tif = the whole box (models that never trained on it),
#                         dtm_test.tif = the held out half (make_patches_garlock_central.py) for models trained on the other half.
# Usage (server, <work dir>/utah, fault_env):
#     bash eval_garlock_central.sh exp_wide512a_s42 [more experiments]
#     DTM=../garlock_central/dtm_test.tif bash eval_garlock_central.sh exp_...
# Env: AREA (default 2), GC (default ../garlock_central), DTM (default $GC/dtm_box.tif)
# Prediction uses the GPU for a few minutes per model; scoring runs under nice so a training run is not slowed.
set -u
GC=${GC:-../garlock_central}
A=${AREA:-2}
DTM=${DTM:-$GC/dtm_box.tif}
[ -f $GC/ch/roughness.tif ] || python make_channels.py one $GC/output_be.tif $GC/ch || exit 1
[ -f $GC/dtm_box.tif ] && [ -f $GC/garlock_central_eval.gpkg ] || python prep_garlock_central.py $GC || exit 1
ok=()
for d in "$@"; do
  [ -f $d/best.pth ] || { echo "$d: best.pth missing, skipped"; continue; }
  V=$(python -c "import json; print(json.load(open('$d/test_results.json'))['config'].get('vit_size', 252))")
  P=$([ "$V" = 504 ] && echo 512 || echo 256)
  if [ ! -f $d/gc_prob.tif ]; then
    echo "$d: predicting (PATCH $P, VIT $V)"
    PATCH=$P VIT_SIZE=$V python predict_region_v8.py $GC/ch $d/gc $d/best.pth >> $d/predict_gc.log 2>&1 \
      || { echo "$d: prediction failed, see $d/predict_gc.log"; continue; }
  fi
  ok+=($d)
done
[ ${#ok[@]} -gt 0 ] || exit 1
AREA=$A DTM=$DTM PROB=gc_prob.tif GPKG=$GC/garlock_central_eval.gpkg OUT=gc_eval.txt nice -n 19 python gc_class_recall.py "${ok[@]}"
