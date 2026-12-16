#!/bin/bash
# wide512g_s42: wide512a_s42 + GRAD=1 (aspect sin, cos replaced by slope weighted aspect = gradient vector).
# One variable changed. Patches are NOT rebuilt (the transform runs inside the model forward).
# Then: wide512a re-scored on the current CA test list (adds Hayward), area matched comparison of
# wide512a, wide512ca4k, wide512g on Utah C and on the CA test mosaics.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_grad.sh > queue_grad.log 2>&1 &
set -u
G=../garlock_ground
export NUM_WORKERS=0 USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 MAX_EPOCHS=60 PATIENCE=12 \
       GARLOCK_DIR=../patches_wgf_p512 AUG_ASPECT=1
name=wide512g_s42; d=exp_$name
echo "===== $name start $(date)"
if ! env SEED=42 GRAD=1 UTAH_DIR=patches_utahW_p512 OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
  echo "train FAILED: $name (see $d.log)"; exit 1
fi
python -c "import json; assert json.load(open('$d/test_results.json'))['config']['grad'], 'grad flag missing'" || exit 1
TG=$(python -c "import json; print(round(json.load(open('$d/test_results.json'))['best_threshold'], 2))")
TU=$(python -c "import json; r=json.load(open('$d/test_results.json')); print(round(r.get('threshold_utah', r['best_threshold']), 2))")
PATCH=512 python predict_region_v8.py $G $d/garlock $d/best.pth >> $d/predict.log 2>&1
python eval_garlock_test.py $G $d/garlock_prob.tif ../patches_wgf_v5/test.npz $TG > $d/ev_garlock.txt 2>&1
PATCH=512 python predict_region_v8.py pilot_c/ch $d/utahC $d/best.pth >> $d/predict.log 2>&1
grep -q "GRAD input True" $d/predict.log || { echo "predict did not use GRAD"; exit 1; }
python eval_utah.py $d/utahC_prob.tif pilot_c/output_be.tif utah_ri280_10k.gpkg $TU > $d/ev_utahC.txt 2>&1
T=$TU python fn_audit.py $d > $d/fn_audit.txt 2>&1
g=$(grep "r= 3 px" $d/ev_garlock.txt | sed 's/  */ /g')
u=$(grep "r= 3 px" $d/ev_utahC.txt | sed 's/  */ /g')
det=$(grep "detected within" $d/fn_audit.txt)
echo "$name | tG $TG tU $TU | Garlock:$g | UtahC:$u | $det" | tee -a queue_summary.txt
bash eval_california.sh $d 2 512 > $d/ca_eval.log 2>&1
echo "===== wide512a on the current CA list (Hayward) $(date)"
[ -f exp_wide512a_s42/ca_eval_list_old.txt ] || mv exp_wide512a_s42/ca_eval_list.txt exp_wide512a_s42/ca_eval_list_old.txt
bash eval_california.sh exp_wide512a_s42 2 512 > exp_wide512a_s42/ca_eval.log 2>&1
echo "===== area matched $(date)"
python area_match.py exp_wide512a_s42 exp_wide512ca4k_s42 exp_wide512g_s42
bash ca_area_match.sh exp_wide512ca4k_s42 exp_wide512a_s42 exp_wide512g_s42
echo "ALL DONE $(date)"
