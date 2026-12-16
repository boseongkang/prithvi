#!/bin/bash
# Two runs, both with the new checkpoint selection (VAL_T=best: per epoch best threshold val bF1, sweep up to 0.93;
# final threshold sweep up to 0.95):
#   wide512cb_s42  California as BACKGROUND only: the 4000 ca4k patches, CGS lines +-15 m left out of every loss
#                  (unknown band), the rest of each California patch is negative. No California positives.
#                  (ALIGN=1 with ALIGN_WARM=999 = the warmup state of wide512cal for the whole run.)
#   wide512av_s42  wide512a_s42 retrained with the new selection, the fair baseline for wide512cb.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_bg.sh > queue_bg.log 2>&1 &
set -u
G=../garlock_ground
export NUM_WORKERS=0 USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 MAX_EPOCHS=60 PATIENCE=12 \
       GARLOCK_DIR=../patches_wgf_p512 AUG_ASPECT=1 VAL_T=best THRESH_MAX=0.97
[ -f patches_utahW_ca4k_p512/train_src.npy ] || { echo "train_src.npy missing (run run_queue_align.sh source step)"; exit 1; }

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
  bash eval_california.sh $d 2 512 > $d/ca_eval.log 2>&1
}

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return 1
  fi
  score $d $name
  echo "===== $name done $(date)"
}

run wide512cb_s42 SEED=42 ALIGN=1 ALIGN_WARM=999 UTAH_DIR=patches_utahW_ca4k_p512
run wide512av_s42 SEED=42 UTAH_DIR=patches_utahW_p512
echo "===== area matched $(date)"
python area_match.py exp_wide512a_s42 exp_wide512av_s42 exp_wide512ca4k_s42 exp_wide512cb_s42
bash ca_area_match.sh exp_wide512ca4k_s42 exp_wide512a_s42 exp_wide512av_s42 exp_wide512cb_s42
echo "ALL DONE $(date)"
