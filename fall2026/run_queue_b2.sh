#!/bin/bash
# B2 = B1 backbone comparison with a SHORT schedule (2026-10-12). Every B1 arm reached its best validation score at
# epoch 2 to 4 of 40 and then declined (training loss kept falling: the trainable parts memorize the training patches),
# so the remaining epochs cost 4 to 10 hours per run for nothing. B2 keeps everything of B1 (data, channels, targets,
# losses, sampler, workers, warmup 600, EMA 0.999, area matched validation metric) but trains 12 epochs with cosine to 0
# over those 12, snapshots every 2 epochs, and runs the two cheap U-Net arms for all seeds first.
# Arms:  b2unet  ResNet34 U-Net, ImageNet init, encoder lr x0.3 | b2unetr same, random init | b2dino frozen DINOv2 + detail branch
# Scores per run (all area matched, 2% predicted area, 10 m): Utah C, Utah B, California test (6 mosaics), central Garlock box.
# Pass rule (fixed before the run, B1 rule plus the two held out California regions): an arm beats another when the
# 3 seed means differ by more than 3 points on Utah C, with the sign confirmed on the California test and the central
# Garlock box (no single seed decision).
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_b2.sh > queue_b2.log 2>&1 &
set -u
G=../garlock_ground
echo "===== queue start $(date)"
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 THRESH_MIN=0.01 THRESH_MAX=0.97 \
       NUM_WORKERS=${NUM_WORKERS:-6} FIXED_EPOCHS=12 WARMUP_STEPS=600 EMA_DECAY=0.999 \
       VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20 SNAP_EVERY=2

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
  grep -E "^arch|trainable params|^schedule|expected batch" $d.log
  grep "\*saved\*" $d.log | tail -n 1
  score $d $name
  echo "===== $name done $(date)"
}

ALL=""
for S in 42 43 44; do
  run b2unet_s$S  SEED=$S ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3
  run b2unetr_s$S SEED=$S ARCH=unet_r34 UNET_PRETRAINED=0 ENC_LR_MULT=1.0
  ALL="$ALL exp_b2unet_s$S exp_b2unetr_s$S"
done
for S in 42 43 44; do
  run b2dino_s$S  SEED=$S ARCH=dino
  ALL="$ALL exp_b2dino_s$S"
done
echo "===== summary $(date)"
bash b1_extra.sh $ALL exp_b1unet_s42 exp_b1unetr_s42 exp_b1dino_s42 exp_wide512a_s42
echo "ALL DONE $(date)"
