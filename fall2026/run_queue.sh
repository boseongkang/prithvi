#!/bin/bash
# Overnight experiment queue. Each run: train -> predict Garlock + Utah C -> full map eval.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue.sh > queue.log 2>&1 &
# Progress:  tail queue.log      Results:  cat queue_summary.txt
# Needs: train_dino_exp.py, predict_region_v8.py, eval_garlock_test.py, eval_utah.py,
#        ../garlock_ground, ../patches_wgf_v5, patches_utahB, pilot_c, utah_ri280_10k.gpkg

G=../garlock_ground

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_exp.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return
  fi
  T=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
  python predict_region_v8.py $G $d/garlock $d/best.pth >> $d/predict.log 2>&1
  python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $T > $d/ev_garlock.txt 2>&1
  python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
  python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $T > $d/ev_utahC.txt 2>&1
  g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
  u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
  echo "$name | t $T | Garlock:$g | UtahC:$u" | tee -a queue_summary.txt
  echo "===== $name done $(date)"
}

# 1-3: Garlock only (v8 setting), three seeds -> natural variance in this environment
run base_s42  USE_UTAH=0 VAL=garlock SEED=42
run base_s1   USE_UTAH=0 VAL=garlock SEED=1
run base_s2   USE_UTAH=0 VAL=garlock SEED=2
# 4-5: Garlock + Utah B, model and threshold chosen on Garlock val only
run mixg_s42  USE_UTAH=1 VAL=garlock SEED=42
run mixg_s1   USE_UTAH=1 VAL=garlock SEED=1
# 6: Garlock + Utah B, mixed val (same as the first mix run, second seed)
run mix_s1    USE_UTAH=1 VAL=all SEED=1

echo "ALL DONE $(date)"
