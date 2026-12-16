#!/bin/bash
# B1 backbone comparison = B0 rerun with the checkpoint selection fixed (2026-10-11).
# B0 problem: b0unet_s42 saved its best at epoch 2. Later epochs had their best val threshold at the sweep floor (0.05),
# so their val bF1 was understated and selection never moved. Fix: validation uses the test metric itself, area
# matched recall (threshold = top 2% of val pixels, score = label pixels with a prediction within 10 m), which has no
# threshold range. Also: snapshot every 4 epochs (snap_epNN.pth) and final threshold sweep from 0.01.
# Arms (same data, channels, targets, losses, sampler as wide512a):
#   b1unet   ResNet34 U-Net, ImageNet init (microsoft/resnet-34), Archaeoscape style first conv, encoder lr x0.3
#   b1dino   frozen DINOv2 ViT-B/14 + detail branch (current model)
#   b1unetr  ResNet34 U-Net, random init
# Common: 6 loader workers, fixed 40 epochs x 600 steps, warmup 600, cosine to 0, EMA 0.999.
# Order: seed 42 of all three arms first (first decision), then seeds 43 and 44.
# Pass rule (fixed before the run): an arm beats another when the 3 seed mean of the Utah C 10 m detection at 2%
# predicted area differs by more than 3 points; a single seed difference counts only above 6 points.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_b1.sh > queue_b1.log 2>&1 &
set -u
G=../garlock_ground
echo "===== queue start $(date)"
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 THRESH_MIN=0.01 THRESH_MAX=0.97 \
       NUM_WORKERS=${NUM_WORKERS:-6} FIXED_EPOCHS=40 WARMUP_STEPS=600 EMA_DECAY=0.999 \
       VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20 SNAP_EVERY=4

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
}

run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  if [ -f $d/fn_audit.txt ]; then echo "skip $name (done)"; return; fi
  echo "===== $name start $(date)  [$*]"
  if ! env "$@" OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then
    echo "train FAILED: $name (see $d.log)"; return 1
  fi
  grep -E "^arch|trainable params|^schedule|expected batch" $d.log
  grep "saved" $d.log | tail -n 1
  score $d $name
  echo "===== $name done $(date)"
}

ALL=""
for S in 42 43 44; do
  run b1unet_s$S  SEED=$S ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3
  run b1dino_s$S  SEED=$S ARCH=dino
  run b1unetr_s$S SEED=$S ARCH=unet_r34 UNET_PRETRAINED=0 ENC_LR_MULT=1.0
  ALL="$ALL exp_b1unet_s$S exp_b1dino_s$S exp_b1unetr_s$S"
done
echo "===== area matched $(date)"
python area_match.py exp_wide512a_s42 $ALL
AREAS=2 bash ca_area_match.sh exp_wide512ca4k_s42 exp_wide512a_s42 $ALL
python b0_summary.py
echo "ALL DONE $(date)"
