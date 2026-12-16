#!/bin/bash
# Rebuild the California patches with the CRS fix, merge with Utah, then train and score wide512ca_s42.
# (The first wide512ca run used NCAL patches whose labels were missing because of the CRS bug.)
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_ca.sh > queue_ca.log 2>&1 &
set -u
G=../garlock_ground
echo "===== patches start $(date)"
rm -rf ../california/patches_ca_p512 ../california/patches_ca patches_utahW_ca_p512 exp_wide512ca_s42
( cd ../california && PATCH=512 python make_patches_california.py write patches_ca_p512 \
  && python make_patches_california.py count patches_ca ) || { echo "patches FAILED"; exit 1; }
python merge_patches.py patches_utahW_ca_p512 patches_utahW_p512 ../california/patches_ca_p512 || { echo "merge FAILED"; exit 1; }
grep -c "NCAL" ../california/patches_ca/ca_test_mosaics.csv | xargs echo "NCAL test mosaics listed:"

export NUM_WORKERS=0 USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 MAX_EPOCHS=60 PATIENCE=12 \
       GARLOCK_DIR=../patches_wgf_p512 AUG_ASPECT=1
name=wide512ca_s42; d=exp_$name
echo "===== $name start $(date)"
if ! env SEED=42 UTAH_DIR=patches_utahW_ca_p512 OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
  echo "train FAILED: $name (see $d.log)"; exit 1
fi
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
python area_match.py $d | tail -n 1
bash eval_california.sh $d 2 512 > $d/ca_eval.log 2>&1
echo "ALL DONE $(date)"
