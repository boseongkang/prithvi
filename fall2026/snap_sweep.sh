#!/bin/bash
# Snapshot sweep (2026-10-22): is the flat terrain collapse a matter of WHICH EPOCH was selected, or of the run itself?
# Finding (slope_strata, 6 runs): on the central Garlock box, flat recall (0 to 5 deg) is set
# by the share of the 2% budget a run spends on flat ground, and some runs
# of both recipes almost stop predicting on flat ground (b3two s44, b5nohs s43, s44). Utah C flat does not show it.
# Test (inference only): every saved snapshot (snap_ep02..12, eval weights) of the b5nohs and b3two runs is predicted on
# the central Garlock box and Utah C and stratified by slope with slope_strata.py.
# Reading, fixed before the run ("collapsed" = flat pred% below 6% on the box; healthy runs were 11 to 25%):
#   selection   a collapsed run has a snapshot with flat pred% >= 10% and similar Utah C recall (within 3 pp)
#               -> the collapse comes and goes with the epoch; next lever is the selection rule or snapshot averaging
#   trajectory  a collapsed run is collapsed at every snapshot -> a property of the run (initialization, data order);
#               next lever is more seeds / ensembling or a training level change, not checkpoint choice
#   The box is used here for diagnosis only, never to pick a model.
# Output: snaps/<run>_epNN/{gc,utahC}_prob.tif, snap_strata_gc.txt, snap_strata_utahC.txt, snap_summary.txt
# Run from <work dir>/utah with fault_env (about 3 minutes per map, 2 maps per snapshot):
#     nohup bash snap_sweep.sh > snap_sweep.log 2>&1 &
# Env: EXPS (runs to sweep), GC_CH (../garlock_central/ch), UT_CH (pilot_c/ch), KEEP_MAPS (1; 0 deletes the
#      probability maps after scoring to save disk, about 0.3 GB per box map)
set -u
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
EXPS=${EXPS:-"exp_b5nohs_s42 exp_b5nohs_s43 exp_b5nohs_s44 exp_b3two_s42 exp_b3two_s43 exp_b3two_s44"}
GC_CH=${GC_CH:-../garlock_central/ch}
UT_CH=${UT_CH:-pilot_c/ch}
KEEP_MAPS=${KEEP_MAPS:-1}
OUT=snaps
for d in $GC_CH $UT_CH; do [ -f $d/slope.tif ] || { echo "$d/slope.tif missing"; exit 1; }; done
mkdir -p $OUT
echo "===== snapshot sweep start $(date)"
LIST=""
for e in $EXPS; do
  [ -f $e/test_results.json ] || { echo "skip $e (no test_results.json)"; continue; }
  snaps=$(ls $e/snap_ep*.pth 2>/dev/null)
  [ -n "$snaps" ] || { echo "skip $e (no snapshots)"; continue; }
  echo "----- $e: $(echo $snaps | wc -w) snapshots, selected epoch $(python -c "import json; print(json.load(open('$e/test_results.json'))['best_epoch'])")"
  for s in $snaps; do
    ep=$(basename $s .pth | sed 's/snap_//')
    d=$OUT/${e#exp_}_$ep
    mkdir -p $d
    [ -f $d/gc_prob.tif ] || PATCH=512 python predict_region_v8.py $GC_CH $d/gc $s >> $d/predict.log 2>&1 || echo "predict gc FAILED $d (see $d/predict.log)"
    [ -f $d/utahC_prob.tif ] || PATCH=512 python predict_region_v8.py $UT_CH $d/utahC $s >> $d/predict.log 2>&1 || echo "predict utahC FAILED $d (see $d/predict.log)"
    rm -f $d/gc_bin.tif $d/utahC_bin.tif
    grep -h "DROP_HS" $d/predict.log | tail -n 1
    LIST="$LIST $d"
  done
done
[ -n "$LIST" ] || { echo "nothing to score"; exit 1; }
echo "===== scoring $(date)"
OUT=snap_strata_gc.txt nice -n 19 python slope_strata.py $LIST > /dev/null
DTM=pilot_c/output_be.tif SLOPE=pilot_c/ch/slope.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
  PROB=utahC_prob.tif OUT=snap_strata_utahC.txt nice -n 19 python slope_strata.py $LIST > /dev/null
python snap_summary.py snap_strata_gc.txt snap_strata_utahC.txt $EXPS | tee snap_summary.txt
if [ "$KEEP_MAPS" = "0" ]; then rm -f $OUT/*/gc_prob.tif $OUT/*/utahC_prob.tif; echo "probability maps deleted"; fi
echo "===== snapshot sweep done $(date)"
