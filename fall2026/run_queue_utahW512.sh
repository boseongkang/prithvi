#!/bin/bash
# Combine the two things that improved results:
#   wide Utah data (all sections except Weber, Nephi)  -> Utah C detection 12.6% to 44%
#   256 m patches (512 px, VIT_SIZE 504)                -> best Garlock score so far
# Only the patch size differs from wide_s42 (same sections, sampler, selection, STEPS, patience).
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_utahW512.sh > queue_utahW512.log 2>&1 &

set -u
G=../garlock_ground
P=patches_utahW_p512
df -h . | tail -n 1

# 1. patches (CPU), then float16 to halve the size
if [ ! -f $P/train_images.npy ]; then
  echo "===== patches start $(date)"
  PATCH=512 python make_patches_utah_all.py write $P || { echo "patches FAILED"; exit 1; }
  python to_fp16.py $P/train_images.npy $P/val_images.npy || { echo "fp16 FAILED"; exit 1; }
  du -sh $P
fi

# 2. train (same as wide_s42 except 512 px patches, VIT_SIZE 504, batch 16)
export NUM_WORKERS=0 UTAH_DIR=$P GARLOCK_DIR=../patches_wgf_p512 USE_UTAH=1 SELECT=hmean \
       VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 MAX_EPOCHS=60 PATIENCE=12
name=wide512_s42; d=exp_$name
echo "===== $name start $(date)"
if ! env SEED=42 OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
  echo "train FAILED: $name (see $d.log)"; exit 1
fi

# 3. evaluate exactly like wide_s42, with 512 px windows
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
echo "ALL DONE $(date)"
