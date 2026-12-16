#!/bin/bash
# B0+ backbone comparison (3 arms x 3 seeds), the first experiment of the Version 2 plan. Same data
# (patches_utahW_p512 + Garlock), same 5 channels, same targets, same losses and sampler as wide512a. Only the
# backbone differs:
#   b0dino   frozen DINOv2 ViT-B/14 + detail branch (current model, 0.69M trainable)
#   b0unet   ResNet34 U-Net, ImageNet init (microsoft/resnet-34), first conv Archaeoscape style, encoder lr x0.3
#   b0unetr  ResNet34 U-Net, random init, encoder lr x1
# Common new training setup (Step 0 of the plan): DataLoader with 6 workers (Gaussian targets now blurred on the
# GPU), fixed 40 epochs x 600 steps, warmup 600 steps, cosine to 0, EMA 0.999 of the weights, checkpoint
# selection on the per epoch best threshold val bF1 at 5 m (VAL_T=best, SEL_TOL_PX=10; the 1.5 m label noise
# ceiling on Utah C is only 27%, see label_ceiling.py), final thresholds up to 0.95.
# Waits for run_queue_bg.sh. Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_b0.sh > queue_b0.log 2>&1 &
# Pass rule (decided before the run): an arm beats another when the 3 seed mean of the Utah C 10 m detection at
# 2% predicted area differs by more than 3 points (about the seed spread).
set -u
G=../garlock_ground
while pgrep -f "bash run_queue_bg.sh" > /dev/null; do sleep 300; done
echo "===== queue start $(date)"
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 VAL_T=best THRESH_MAX=0.97 \
       NUM_WORKERS=${NUM_WORKERS:-6} FIXED_EPOCHS=40 WARMUP_STEPS=600 EMA_DECAY=0.999 SEL_TOL_PX=10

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
  grep -E "^arch|trainable params|^schedule" $d.log
  score $d $name
  echo "===== $name done $(date)"
}

ALL=""
for S in 42 43 44; do
  run b0unet_s$S  SEED=$S ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3
  run b0unetr_s$S SEED=$S ARCH=unet_r34 UNET_PRETRAINED=0 ENC_LR_MULT=1.0
  run b0dino_s$S  SEED=$S ARCH=dino
  ALL="$ALL exp_b0unet_s$S exp_b0unetr_s$S exp_b0dino_s$S"
done
echo "===== area matched $(date)"
python area_match.py exp_wide512a_s42 $ALL
bash ca_area_match.sh exp_wide512ca4k_s42 exp_wide512a_s42 $ALL
python b0_summary.py
echo "ALL DONE $(date)"
