#!/bin/bash
# Literature recipes, round 2. Waits for all earlier queues.
# Garlock only runs use two seeds each so they can be compared with base_s42, base_s1, base_s2.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_round2.sh > queue_round2.log 2>&1 &
# Needs patches_utahB_bands (make_patches_utah_bands.py + convert_patches.py) for the last run.

G=../garlock_ground
export NUM_WORKERS=0

while pgrep -f "bash run_queue.sh" > /dev/null || pgrep -f "bash run_queue_big.sh" > /dev/null \
      || pgrep -f "bash run_queue_next.sh" > /dev/null; do sleep 300; done
echo "previous queues finished $(date)"

evaluate () {   # usage: evaluate <dir> <name>   (BACKBONE etc. come from the environment)
  d=$1; name=$2
  T=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
  python predict_region_v8.py $G $d/garlock $d/best.pth >> $d/predict.log 2>&1
  python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $T > $d/ev_garlock.txt 2>&1
  python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
  python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $T > $d/ev_utahC.txt 2>&1
  g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
  u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
  echo "$name | t $T | Garlock:$g | UtahC:$u" | tee -a queue_summary.txt
}

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return
  fi
  ( export "$@"; evaluate $d $name )
  echo "===== $name done $(date)"
}

# L1: class dependent ignore bands (certain 10 px, approximate 34 px), Garlock only
run bands_s42  USE_UTAH=0 SELECT=garlock BANDS=1 SEED=42
run bands_s1   USE_UTAH=0 SELECT=garlock BANDS=1 SEED=1
# L3: tolerant loss = differentiable buffered F1 (replaces clDice), Garlock only
run tol_s42    USE_UTAH=0 SELECT=garlock TOPO=tolerant SEED=42
run tol_s1     USE_UTAH=0 SELECT=garlock TOPO=tolerant SEED=1
# B1: DINOv2 with registers (Apache 2.0), Garlock only
run reg_s42    USE_UTAH=0 SELECT=garlock BACKBONE=facebook/dinov2-with-registers-base SEED=42
run reg_s1     USE_UTAH=0 SELECT=garlock BACKBONE=facebook/dinov2-with-registers-base SEED=1
# L1 + N1 on the mix: Utah patches with Moderately (positive) and Inferred (ignore band), none discarded
if [ -f patches_utahB_bands/train_images.npy ]; then
  run qbands_s42 USE_UTAH=1 UTAH_DIR=patches_utahB_bands SAMPLER=quota QUOTA_G=0.5 SELECT=garlock BANDS=1 SEED=42
else
  echo "skip qbands_s42: patches_utahB_bands not prepared"
fi

echo "ALL DONE $(date)"
