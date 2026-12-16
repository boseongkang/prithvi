#!/bin/bash
# wide512cal_s42: wide512ca4k_s42 (same 4000 California CGS patches, same settings) + ALIGN=1.
# The only change is how the California labels are used: latent shift alignment (E step on the model's own
# prediction, +-15 m), unknown band where the model does not see the trace. Utah and Garlock losses unchanged.
# Goal: keep the California gain of ca4k (CA 2% area 28.9%) without the Utah C loss (42.0% vs wide512a 47.7%).
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_align.sh > queue_align.log 2>&1 &
set -u
G=../garlock_ground
D=patches_utahW_ca4k_p512
echo "===== source flags $(date)"
python - <<'PY' || { echo "src FAILED"; exit 1; }
import numpy as np
nu = len(np.load("patches_utahW_p512/train_cert.npy", mmap_mode="r"))
n = len(np.load("patches_utahW_ca4k_p512/train_cert.npy", mmap_mode="r"))
assert n - nu == 4000, (n, nu)
np.save("patches_utahW_ca4k_p512/train_src.npy", np.r_[np.zeros(nu, np.uint8), np.ones(n - nu, np.uint8)])
nv = len(np.load("patches_utahW_ca4k_p512/val_cert.npy", mmap_mode="r"))
np.save("patches_utahW_ca4k_p512/val_src.npy", np.zeros(nv, np.uint8))
print(f"train {n}: Utah {nu}, California {n - nu} | val {nv} (Utah)")
PY
export NUM_WORKERS=0 USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 MAX_EPOCHS=60 PATIENCE=12 \
       GARLOCK_DIR=../patches_wgf_p512 AUG_ASPECT=1
name=wide512cal_s42; d=exp_$name
echo "===== $name start $(date)"
if ! env SEED=42 ALIGN=1 UTAH_DIR=$D OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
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
bash eval_california.sh $d 2 512 > $d/ca_eval.log 2>&1
echo "===== area matched $(date)"
python area_match.py exp_wide512a_s42 exp_wide512ca4k_s42 $d
bash ca_area_match.sh exp_wide512ca4k_s42 exp_wide512a_s42 $d
echo "ALL DONE $(date)"
