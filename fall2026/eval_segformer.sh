#!/bin/bash
# Full map evaluation (Garlock test 1.5 m and Utah C) for SegFormer checkpoints,
# same predictor, windows and evaluators as the DINOv2 runs.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash eval_segformer.sh v6c v6c_s1 v6c_s2 > eval_segformer.log 2>&1 &
# Each name X uses ../outputs_wgf_X/best.pth and ../train_segformer_wgf_X.py.

G=../garlock_ground
for name in "$@"; do
  d=../outputs_wgf_$name
  script=../train_segformer_wgf_$name.py
  if [ ! -f $d/test_results.json ] || [ ! -f $script ]; then
    echo "skip $name: missing $d/test_results.json or $script"; continue
  fi
  T=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
  echo "===== $name start $(date)  threshold $T"
  export MODEL=segformer SEG_SCRIPT=$script
  python predict_region_v8.py $G $d/garlock $d/best.pth > $d/predict.log 2>&1
  grep -E "state_dict|WARNING" $d/predict.log | head -n 2
  python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $T > $d/ev_garlock.txt 2>&1
  python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
  python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $T > $d/ev_utahC.txt 2>&1
  g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
  u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
  echo "seg_$name | t $T | Garlock:$g | UtahC:$u" | tee -a queue_summary.txt
done
echo "ALL DONE $(date)"
