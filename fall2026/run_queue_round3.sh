#!/bin/bash
# Round 3. Waits for all earlier queues, then
#   (a) extra seeds for the 256 m runs (same script and settings as mix512_s42 / mixg512_s42),
#   (b) PU learning on Garlock only, 128 m, two seeds each (compare with base_s42, base_s1, base_s2).
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_round3.sh > queue_round3.log 2>&1 &

G=../garlock_ground
export NUM_WORKERS=0

while pgrep -f "bash run_queue.sh" > /dev/null || pgrep -f "bash run_queue_big.sh" > /dev/null \
      || pgrep -f "bash run_queue_next.sh" > /dev/null || pgrep -f "bash run_queue_round2.sh" > /dev/null; do
  sleep 300
done
echo "previous queues finished $(date)"

evaluate () {   # usage: evaluate <dir> <name> <patch px>
  d=$1; name=$2; p=$3
  T=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
  PATCH=$p python predict_region_v8.py $G $d/garlock $d/best.pth >> $d/predict.log 2>&1
  python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $T > $d/ev_garlock.txt 2>&1
  PATCH=$p python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
  python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $T > $d/ev_utahC.txt 2>&1
  g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
  u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
  echo "$name | t $T | Garlock:$g | UtahC:$u" | tee -a queue_summary.txt
}

run_big () {   # 256 m, train_dino_exp.py exactly as in run_queue_big.sh
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env VIT_SIZE=504 GARLOCK_DIR=../patches_wgf_p512 UTAH_DIR=patches_utahB_p512 BATCH_SIZE=16 \
         "$@" OUT_DIR=$d python train_dino_exp.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return
  fi
  ( export VIT_SIZE=504; evaluate $d $name 512 )
  echo "===== $name done $(date)"
}

run () {   # 128 m, train_dino_next.py
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return
  fi
  evaluate $d $name 256
  echo "===== $name done $(date)"
}

# (a) seeds for the 256 m comparison (s42 already done)
run_big mix512_s1    USE_UTAH=1 VAL=all SEED=1
run_big mixg512_s1   USE_UTAH=1 VAL=garlock SEED=1
run_big base512_s1   USE_UTAH=0 VAL=garlock SEED=1
run_big mix512_s2    USE_UTAH=1 VAL=all SEED=2
run_big mixg512_s2   USE_UTAH=1 VAL=garlock SEED=2
run_big base512_s2   USE_UTAH=0 VAL=garlock SEED=2

# (b) PU learning, Garlock only, 128 m
run pu_s42    USE_UTAH=0 SELECT=garlock PU=nnpu SEED=42
run pu_s1     USE_UTAH=0 SELECT=garlock PU=nnpu SEED=1
run drop_s42  USE_UTAH=0 SELECT=garlock PU=drop SEED=42
run drop_s1   USE_UTAH=0 SELECT=garlock PU=drop SEED=1

echo "ALL DONE $(date)"
