#!/bin/bash
# Wide Utah training (all sections except Weber and Nephi), 128 m patches, runs now (does not wait).
# Compare with mixg_s42 / q50_s42 (Garlock + Utah B only) on the same test maps.
# Utah threshold = threshold picked on the Utah VAL sections (Malad City, Clarkston Mountain),
# which the model never trained on, so it is a fair choice for unseen Utah sections.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_utahW.sh > queue_utahW.log 2>&1 &

G=../garlock_ground
export NUM_WORKERS=0 UTAH_DIR=patches_utahW USE_UTAH=1 SELECT=hmean STEPS=600 MAX_EPOCHS=60 PATIENCE=12

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return
  fi
  TG=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
  TU=$(python -c "import json; r=json.load(open('$d/test_results.json')); print(round(r.get('threshold_utah', r['best_threshold']), 2))")
  python predict_region_v8.py $G $d/garlock $d/best.pth >> $d/predict.log 2>&1
  python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $TG > $d/ev_garlock.txt 2>&1
  python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
  python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $TU > $d/ev_utahC.txt 2>&1
  T=$TU python fn_audit.py $d > $d/fn_audit.txt 2>&1
  g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
  u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
  det=$(grep "detected within" $d/fn_audit.txt)
  echo "$name | tG $TG tU $TU | Garlock:$g | UtahC:$u | $det" | tee -a queue_summary.txt
  echo "===== $name done $(date)"
}

run wide_s42   SEED=42
run wideq_s42  SEED=42 SAMPLER=quota QUOTA_G=0.5

echo "ALL DONE $(date)"
