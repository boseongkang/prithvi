#!/bin/bash
# Next GPU queue, one variable at a time on top of wide512_s42 (256 m patches, wide Utah):
#   wide512a_s42   AUG_ASPECT=1   flips / rot90 now also transform the aspect sin, cos channels (train aug and TTA)
#   wide512ca_s42  AUG_ASPECT=1 + California CGS patches (approximate class) merged into the Utah set
#                  (runs only if patches_utahW_ca_p512 exists; see make_patches_california.py and merge_patches.py)
# Each run is scored on Garlock test, Utah C (fn_audit) and the California test zones (eval_california.sh).
# Waits for run_queue_utahW512.sh. Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_next2.sh > queue_next2.log 2>&1 &
set -u
G=../garlock_ground
while pgrep -f "bash run_queue_utahW512.sh" > /dev/null; do sleep 300; done
echo "wide512 finished $(date)"
export NUM_WORKERS=0 USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 MAX_EPOCHS=60 PATIENCE=12 \
       GARLOCK_DIR=../patches_wgf_p512 AUG_ASPECT=1

score () {   # usage: score <exp dir> <name>
  d=$1; name=$2
  TG=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
  TU=$(python -c "import json; r=json.load(open('$d/test_results.json')); print(round(r.get('threshold_utah', r['best_threshold']), 2))")
  PATCH=512 python predict_region_v8.py $G $d/garlock $d/best.pth >> $d/predict.log 2>&1
  python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $TG > $d/ev_garlock.txt 2>&1
  PATCH=512 python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
  python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $TU > $d/ev_utahC.txt 2>&1
  T=$TU python fn_audit.py $d > $d/fn_audit.txt 2>&1
  g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
  u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
  det=$(grep "detected within" $d/fn_audit.txt)
  echo "$name | tG $TG tU $TU | Garlock:$g | UtahC:$u | $det" | tee -a queue_summary.txt
  [ -f ../california/patches_ca/ca_test_mosaics.csv ] && bash eval_california.sh $d 2 512 > $d/ca_eval.log 2>&1
}

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return
  fi
  score $d $name
  echo "===== $name done $(date)"
}

run wide512a_s42  SEED=42 UTAH_DIR=patches_utahW_p512
if [ -f patches_utahW_ca_p512/train_images.npy ]; then
  run wide512ca_s42 SEED=42 UTAH_DIR=patches_utahW_ca_p512
else
  echo "patches_utahW_ca_p512 not found, wide512ca skipped"
fi
echo "ALL DONE $(date)"
