#!/bin/bash
# Larger context: 512 px patches (256 m), DINOv2 input 504 px (36x36 tokens, still 7.1 m per token).
# Waits until run_queue.sh has finished, then trains, predicts and scores three models.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_big.sh > queue_big.log 2>&1 &
# Needs: ../patches_wgf_p512 and patches_utahB_p512 with .npy files (convert_patches.py)

G=../garlock_ground
export VIT_SIZE=504
BIG="GARLOCK_DIR=../patches_wgf_p512 UTAH_DIR=patches_utahB_p512 BATCH_SIZE=16"

while pgrep -f "bash run_queue.sh" > /dev/null; do sleep 300; done
echo "previous queue finished $(date)"

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env $BIG "$@" OUT_DIR=$d python train_dino_exp.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return
  fi
  T=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
  PATCH=512 python predict_region_v8.py $G $d/garlock $d/best.pth >> $d/predict.log 2>&1
  python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $T > $d/ev_garlock.txt 2>&1
  PATCH=512 python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
  python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $T > $d/ev_utahC.txt 2>&1
  g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
  u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
  echo "$name | t $T | Garlock:$g | UtahC:$u" | tee -a queue_summary.txt
  echo "===== $name done $(date)"
}

run base512_s42  USE_UTAH=0 VAL=garlock SEED=42
run mixg512_s42  USE_UTAH=1 VAL=garlock SEED=42
run mix512_s42   USE_UTAH=1 VAL=all SEED=42

echo "ALL DONE $(date)"
