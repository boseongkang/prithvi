#!/bin/bash
# Literature recipes, round 1 (128 m patches). Waits for run_queue.sh and run_queue_big.sh.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_next.sh > queue_next.log 2>&1 &
# Results are appended to queue_summary.txt like the other queues.

G=../garlock_ground
V8=../outputs_wgf_v8/best.pth
export NUM_WORKERS=0

while pgrep -f "bash run_queue.sh" > /dev/null || pgrep -f "bash run_queue_big.sh" > /dev/null; do sleep 300; done
echo "previous queues finished $(date)"

evaluate () {   # usage: evaluate <dir> <name>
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
  evaluate $d $name
  echo "===== $name done $(date)"
}

# N1: equal share batches (16 Garlock + 16 Utah), checkpoint and threshold on Garlock val
run q50_s42      USE_UTAH=1 SAMPLER=quota QUOTA_G=0.5 SELECT=garlock SEED=42
# N1 + N2: warm start from v8 and distil v8 logits on Garlock items only (alpha 0.5)
run q50kd_s42    USE_UTAH=1 SAMPLER=quota QUOTA_G=0.5 SELECT=garlock SEED=42 INIT=$V8 TEACHER=$V8 KD_ALPHA=0.5
# L5: Skeleton Recall instead of clDice, Garlock only (compare with base_s42)
run skr_base_s42 USE_UTAH=0 SELECT=garlock SEED=42 TOPO=skelrecall

# N3: endpoint fusion of v8 and the warm started mixed model
if [ -f exp_q50kd_s42/best.pth ]; then
  echo "===== fusion start $(date)"
  USE_UTAH=1 python fuse_heads.py $V8 exp_q50kd_s42/best.pth exp_q50kd_s42 | tee exp_q50kd_s42/fusion.txt
  for f in exp_q50kd_s42/fused_a*; do
    a=${f##*fused_a}
    if [ "$a" != "0.00" ] && [ "$a" != "1.00" ]; then evaluate $f fuse_a$a; fi
  done
fi

echo "ALL DONE $(date)"
