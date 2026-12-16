#!/bin/bash
# Checkpoint rule comparison (2026-10-22), inference only, b5nohs seeds 42..46.
# Why: the snapshot sweep showed that flat ground fault scarps are learned late in every run (box flat pred% 4 to 9 at
# epochs 2 to 4, 18 to 34 at epochs 10 to 12) and that the selected epoch decides the regional balance: runs that
# selected epoch 2 or 3 (s43, s44) almost stop predicting on flat ground, and probability averaging lets those two
# dilute the ensemble (ens_nohs5 box flat pred 8.7% while three members are at 14 to 20%).
# Rules compared (none of them looks at a test region):
#   R0  current: the epoch with the best validation score (hmean of Utah W and Garlock W validation, area metric)
#   R1  last epoch: snap_ep12
#   R2  late snapshot mean: probability maps of snap_ep08, ep10, ep12 averaged (prediction average, not weight
#       average, so the U-Net BatchNorm statistics need no recomputation)
# Each rule also gives a 5 seed ensemble (plain probability mean, as ens_nohs5).
# Pre-registered verdict (fixed before the run, 10-20 frame: Utah C and CA decide, central Garlock box reported only):
#   ADOPT       5 seed single model mean: CA >= R0 + 3 pp and Utah C >= R0 - 3 pp
#   TRADE-OFF   CA >= R0 + 3 pp but Utah C < R0 - 3 pp -> no adoption, take it to the advisors (California is the
#               goal, Utah C has the cleanest labels)
#   NO GAIN     CA < R0 + 3 pp
#   R0 reference (single model means, 5 seeds): Utah C 55.7, CA 39.4 (from b1_extra, 2026-10-22)
# Run from <work dir>/utah with fault_env (about 1 minute per map, 9 maps per snapshot, 15 snapshots;
# the snapshot sweep maps of s42..s44 are reused):
#     nohup bash snap_rules.sh > snap_rules.log 2>&1 &
set -u
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
CA=../california
LIST=exp_wide512a_s42/ca_eval_list.txt
SEEDS=${SEEDS:-"42 43 44 45 46"}
EPS=${EPS:-"08 10 12"}
UB_CH=${UB_CH:-pilot_b/ch}
for f in $LIST ensemble_maps.py b1_extra.sh predict_region_v8.py rules_summary.py; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
for d in pilot_c/ch ../garlock_central/ch; do [ -f $d/slope.tif ] || { echo "missing $d"; exit 1; }; done
[ -f $UB_CH/slope.tif ] || { echo "note: $UB_CH missing, Utah B skipped"; UB_CH=""; }
pred () {   # pred <channel dir> <out prefix> <checkpoint>; reuses an existing map
  [ -f $2_prob.tif ] && return 0
  PATCH=512 VIT_SIZE=504 python predict_region_v8.py $1 $2 $3 >> $(dirname $2)/predict.log 2>&1 || echo "predict FAILED $2"
  rm -f $2_bin.tif
}
echo "===== snap rules start $(date)"
ALL=""
for S in $SEEDS; do
  src=exp_b5nohs_s$S
  [ -f $src/test_results.json ] || { echo "skip $src (not finished)"; continue; }
  LATE=""
  for E in $EPS; do
    snap=$src/snap_ep$E.pth
    [ -f $snap ] || { echo "missing $snap"; continue; }
    d=exp_snp_s${S}_ep$E
    mkdir -p $d
    ln -sf ../$snap $d/best.pth
    cp $src/test_results.json $d/test_results.json
    cp $LIST $d/ca_eval_list.txt
    sw=snaps/b5nohs_s${S}_ep$E                        # maps from snap_sweep.sh, if present
    for r in gc utahC; do [ -f $d/${r}_prob.tif ] || { [ -f $sw/${r}_prob.tif ] && ln -sf ../$sw/${r}_prob.tif $d/${r}_prob.tif; }; done
    pred ../garlock_central/ch $d/gc $d/best.pth
    pred pilot_c/ch $d/utahC $d/best.pth
    [ -n "$UB_CH" ] && pred $UB_CH $d/utahB $d/best.pth
    while read m zone km; do pred $CA/ot_ch/$m $d/ca_$m $d/best.pth; done < $LIST
    touch $d/ca_eval.txt                               # marker b1_extra.sh expects
    echo "$d ready $(date +%H:%M)"
    LATE="$LATE $d"
  done
  python ensemble_maps.py late_s$S $LATE | tail -n 1                    # R2 for this seed
  ALL="$ALL exp_snp_s${S}_ep12 exp_late_s$S"
done
R1=$(for S in $SEEDS; do [ -d exp_snp_s${S}_ep12 ] && echo -n "exp_snp_s${S}_ep12 "; done)
R2=$(for S in $SEEDS; do [ -d exp_late_s$S ] && echo -n "exp_late_s$S "; done)
python ensemble_maps.py ens_r1 $R1 | tail -n 1
python ensemble_maps.py ens_r2 $R2 | tail -n 1
R0=$(for S in $SEEDS; do echo -n "exp_b5nohs_s$S "; done)
bash b1_extra.sh $R0 exp_ens_nohs5 $ALL exp_ens_r1 exp_ens_r2 > snap_rules_scores.txt 2>&1
tail -n 25 snap_rules_scores.txt
python rules_summary.py snap_rules_scores.txt "$SEEDS" | tee snap_rules_summary.txt
echo "===== snap rules done $(date)"
