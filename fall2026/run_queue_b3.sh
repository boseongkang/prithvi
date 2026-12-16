#!/bin/bash
# B3 (2026-10-15): California CGS coarse labels on the B2 winner (ImageNet ResNet34 U-Net, 12 epoch recipe).
# Question: can the large but about 10 m imprecise CGS "Accurately Located" label pool (../california/patches_ca_p512)
# raise the California test score without losing the precise label generalization (Utah C)?
# Arms (same data otherwise, same recipe as b2unet, 3 seeds each):
#   b3mix  4000 random CGS patches pooled with the precise patches, labels as the approximate class (the ca4k recipe)
#   b3two  the whole CGS pool (minus the central Garlock block + 1 km), a fixed half of every batch, trained on a
#          second head of the shared trunk (Luo and Yang, ECCV 2020); evaluation uses the precise head
# Control: exp_b2unet_s42..44 (Utah C 49.6, CA 31.1 as 3 seed means).
# Pass rule (fixed before the run): the California 3 seed mean rises by more than 5 points over 31.1 while the
# Utah C 3 seed mean drops by less than 5 points; the central Garlock box (age agnostic positives) confirms the sign.
# Second question: does b3two avoid the Utah drop that b3mix is expected to show?
# Needs: ../california/patches_ca_p512/exclude_gc.npy (ca_exclude_box.py), train_dino_next.py with COARSE_* / N_HEADS,
#        unet_models.py with n_heads, predict_region_v8.py reading n_heads, prep_garlock_central.py (age agnostic eval).
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_b3.sh > queue_b3.log 2>&1 &
set -u
G=../garlock_ground
CA=../california/patches_ca_p512
echo "===== queue start $(date)"
[ -f $CA/exclude_gc.npy ] || { echo "missing $CA/exclude_gc.npy (run ca_exclude_box.py in ../california first)"; exit 1; }
python prep_garlock_central.py ../garlock_central | tail -n 3          # age agnostic eval classes (idempotent)
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 THRESH_MIN=0.01 THRESH_MAX=0.97 \
       NUM_WORKERS=${NUM_WORKERS:-6} FIXED_EPOCHS=12 WARMUP_STEPS=600 EMA_DECAY=0.999 \
       VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20 SNAP_EVERY=2 \
       ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3 \
       COARSE_DIR=$CA COARSE_EXCLUDE=$CA/exclude_gc.npy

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
  python area_match.py $d | tail -n 1
  bash indomain_ceiling.sh $d | grep utahB
  bash eval_california.sh $d 2 512 > $d/ca_eval.log 2>&1
  bash eval_garlock_central.sh $d > $d/gc_eval.log 2>&1
  grep "gc_prob" $d/gc_eval.log | tail -n 1
}

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  if [ -f $d/gc_eval.log ]; then echo "skip $name (done)"; return; fi
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return 1
  fi
  grep -E "^coarse:|^arch|trainable params|^schedule|expected batch|^sampler" $d.log
  grep "\*saved\*" $d.log | tail -n 1
  score $d $name
  echo "===== $name done $(date)"
}

ALL=""
for S in 42 43 44; do
  run b3mix_s$S SEED=$S COARSE_MAX=4000 COARSE_MODE=pooled N_HEADS=1
  run b3two_s$S SEED=$S COARSE_MAX=0 COARSE_MODE=quota QUOTA_C=0.5 N_HEADS=2
  ALL="$ALL exp_b3mix_s$S exp_b3two_s$S"
done
echo "===== summary $(date)"
bash b1_extra.sh $ALL exp_b2unet_s42 exp_b2unet_s43 exp_b2unet_s44 exp_ens_unet3
echo "ALL DONE $(date)"
