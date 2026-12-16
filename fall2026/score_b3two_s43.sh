#!/bin/bash
# Recovery for exp_b3two_s43 (2026-10-17): the 12 epochs finished (best.pth = epoch 11, snap_ep12 written 22:05) but the
# training process never left the final evaluation (no test_results.json after more than 2 hours; s42 needed under
# 25 minutes for evaluation plus scoring). This script
#   1. stops any leftover train_dino_next.py (the hung main process and its DataLoader workers) and waits for
#      run_queue_b3.sh to finish its summary,
#   2. reruns only the final evaluation from best.pth (MAX_EPOCHS=0: no training step, no workers; verified on fake
#      data to give the same test_results.json as the normal path), restoring best_epoch from the training log,
#   3. runs the same scoring as score() in run_queue_b3.sh, then the summary table (b1_extra.sh).
# Run from <work dir>/utah with fault_env active:
#     nohup bash score_b3two_s43.sh > score_s43.log 2>&1 &
set -u
G=../garlock_ground
CA=../california/patches_ca_p512
d=exp_b3two_s43; name=b3two_s43
[ -f $d/best.pth ] || { echo "missing $d/best.pth"; exit 1; }
echo "===== recovery start $(date)"
if pgrep -f "python train_dino_next.py" > /dev/null; then
  echo "stopping leftover train_dino_next.py: $(pgrep -f 'python train_dino_next.py' | wc -l) processes"
  pkill -TERM -f "python train_dino_next.py"; sleep 30
  pgrep -f "python train_dino_next.py" > /dev/null && { pkill -KILL -f "python train_dino_next.py"; sleep 10; }
fi
while pgrep -f "run_queue_b3.sh" > /dev/null; do echo "waiting for run_queue_b3.sh to finish its summary ..."; sleep 60; done
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 THRESH_MIN=0.01 THRESH_MAX=0.97 \
       NUM_WORKERS=0 FIXED_EPOCHS=0 MAX_EPOCHS=0 WARMUP_STEPS=600 EMA_DECAY=0.999 \
       VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20 SNAP_EVERY=0 \
       ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3 \
       COARSE_DIR=$CA COARSE_EXCLUDE=$CA/exclude_gc.npy COARSE_MAX=0 COARSE_MODE=quota QUOTA_C=0.5 N_HEADS=2 SEED=43
if [ ! -f $d/test_results.json ]; then
  echo "===== $name final evaluation only $(date)"
  if ! OUT_DIR=$d python train_dino_next.py > $d/eval_only.log 2>&1; then echo "eval FAILED (see $d/eval_only.log)"; exit 1; fi
  grep -E "best threshold|Utah val:|test_buffered|saved ->" $d/eval_only.log
  BE=$(grep "\*saved\*" $d.log | tail -n 1 | awk '{print $2}')      # best epoch from the training log (eval only run writes -1)
  python -c "import json; p='$d/test_results.json'; r=json.load(open(p)); r['best_epoch']=int('$BE'); json.dump(r, open(p,'w'), indent=2); print('best_epoch set to', r['best_epoch'])"
fi
echo "===== $name scoring $(date)"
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
echo "===== summary $(date)"
bash b1_extra.sh exp_b3mix_s42 exp_b3two_s42 exp_b3mix_s43 exp_b3two_s43 exp_b3mix_s44 exp_b3two_s44 \
                 exp_b2unet_s42 exp_b2unet_s43 exp_b2unet_s44 exp_ens_unet3
echo "ALL DONE $(date)"
