#!/bin/bash
# B4 (2026-10-17): does more California terrain exposure of the trunk add to b3two?
# Arm (a) b4seq, sequential coarse pretraining (Kaiser et al. 2017):
#   b4pre      trunk + coarse head trained on the CGS pool alone (COARSE_MODE=only, 24 epochs x 600 steps = about 5
#              passes over 42,539 patches), last EMA weights kept, snapshots every 4 epochs for a later length ablation
#   b4seq_s4?  the b3two recipe (two heads, precise 8 + coarse 8 per batch, 12 epochs) warm started from b4pre/best.pth
# Control: exp_b3two_s42..44 (3 seed means Utah C 51.1 / Utah B 63.1 / CA 37.1; ens_two3 51.1 / 64.9 / 38.6).
# Pass rule (fixed before the run): Utah C 3 seed mean drops by less than 5 points, and either the CA 3 seed mean
# rises by more than 5 points (> 42.1) or the central Garlock 3 seed mean rises by more than 5 points while
# the other California metric does not fall by more than 3 points. The per mosaic CA table is read alongside:
# gains on the label grounded mosaics (SoCAL_c270_-510, NCAL_c-190_-40, SoCAL_c170_-170) with no change on the
# chance level or urban ones (SoCAL_c350_-570, NCAL_c-180_-50) is the terrain learning signature.
# Needs: train_dino_next.py 765a5942 or later (COARSE_MODE=only, SKIP_FINAL_EVAL), the B3 files.
# Two process scheme (2026-10-18): training exits right after the last epoch (SKIP_FINAL_EVAL=1) and the final
# evaluation (TTA on the validation sets, threshold sweep, test_results.json) runs as a fresh worker free python
# process. The in process evaluation hung twice (b3two_s43, b4seq_s42) while the fresh process takes 5 minutes.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_b4.sh > queue_b4.log 2>&1 &
set -u
G=../garlock_ground
CA=../california/patches_ca_p512
echo "===== queue start $(date)"
case "$(command -v python)" in *fault_env*) ;; *) echo "python is not the fault_env one ($(command -v python)); run: source ~/fault-pipeline/fault_env/bin/activate"; exit 1;; esac
[ -f $CA/exclude_gc.npy ] || { echo "missing $CA/exclude_gc.npy"; exit 1; }
for S in 42 43 44; do [ -f exp_b3two_s$S/gc_eval.log ] || { echo "control exp_b3two_s$S not finished"; exit 1; }; done
grep -q 'SKIP_FINAL_EVAL' train_dino_next.py || { echo "train_dino_next.py has no SKIP_FINAL_EVAL (apply the 2026-10-18 patch)"; exit 1; }
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 THRESH_MIN=0.01 THRESH_MAX=0.97 \
       NUM_WORKERS=${NUM_WORKERS:-6} WARMUP_STEPS=600 EMA_DECAY=0.999 \
       VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20 \
       ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3 \
       COARSE_DIR=$CA COARSE_EXCLUDE=$CA/exclude_gc.npy COARSE_MAX=0 N_HEADS=2

train () {   # usage: train <exp dir> VAR=value ...   (training only; retries a start up CUDA out of memory, seen on 2026-10-16 when the GPU was briefly taken)
  d=$1; shift
  for attempt in 1 2 3; do
    if env "$@" SKIP_FINAL_EVAL=1 OUT_DIR=$d python train_dino_next.py > $d.log 2>&1; then return 0; fi
    if grep -q "CUDA error: out of memory\|CUDA_ERROR_OUT_OF_MEMORY" $d.log && ! grep -q "^ep " $d.log; then
      echo "start up CUDA out of memory (attempt $attempt), retry in 120 s"; sleep 120; continue
    fi
    return 1
  done
  return 1
}

evalonly () {   # usage: evalonly <exp dir> VAR=value ...   fresh process: loads best.pth, writes test_results.json (about 5 minutes)
  d=$1; shift
  env "$@" INIT= FIXED_EPOCHS=0 MAX_EPOCHS=0 NUM_WORKERS=0 SNAP_EVERY=0 OUT_DIR=$d python train_dino_next.py > $d.eval.log 2>&1 || return 1
  BE=$(grep "\*saved\*" $d.log | tail -n 1 | awk '{print $2}')          # the eval only run writes best_epoch -1
  [ -n "$BE" ] && python -c "import json; p='$d/test_results.json'; r=json.load(open(p)); r['best_epoch']=int('$BE'); json.dump(r, open(p,'w'), indent=2)"
  grep -E "best threshold|Utah val:|test_buffered" $d.eval.log
}

score () {   # same as run_queue_b3.sh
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

# ---- stage 1: pretraining on the CGS pool (no scoring: the precise head is untrained) ----
d=exp_b4pre
if [ -f $d/test_results.json ]; then echo "skip b4pre (done)"; else
  echo "===== b4pre start $(date)  [SEED=42 COARSE_MODE=only FIXED_EPOCHS=24 SNAP_EVERY=4]"
  if ! train $d SEED=42 COARSE_MODE=only FIXED_EPOCHS=24 SNAP_EVERY=4; then echo "train FAILED: b4pre (see $d.log)"; exit 1; fi
  grep -E "^coarse:|^sampler|^schedule|^ep +(1|8|16|24) " $d.log
  evalonly $d SEED=42 COARSE_MODE=only || { echo "eval FAILED: b4pre (see $d.eval.log)"; exit 1; }
  echo "===== b4pre done $(date)"
fi
[ -f exp_b4pre/best.pth ] || { echo "missing exp_b4pre/best.pth"; exit 1; }

# ---- stage 2: the b3two recipe warm started from the pretrained trunk, 3 seeds ----
run () {   # usage: run <name> VAR=value ...
  name=$1; shift
  d=exp_$name
  if [ -f $d/gc_eval.log ]; then echo "skip $name (done)"; return; fi
  echo "===== $name start $(date)  [$*]"
  if [ ! -f $d/test_results.json ]; then
    if [ -f $d/snap_ep12.pth ]; then echo "training already finished (snap_ep12.pth), evaluation only"; else
      if ! train $d "$@"; then echo "train FAILED: $name (see $d.log)"; return 1; fi
    fi
    grep -E "^coarse:|warm start|expected batch|^sampler|^done in" $d.log
    grep "\*saved\*" $d.log | tail -n 1
    if ! evalonly $d "$@"; then echo "eval FAILED: $name (see $d.eval.log)"; return 1; fi
  fi
  score $d $name
  echo "===== $name done $(date)"
}
ALL=""
for S in 42 43 44; do
  run b4seq_s$S SEED=$S COARSE_MODE=quota QUOTA_C=0.5 FIXED_EPOCHS=12 SNAP_EVERY=2 INIT=exp_b4pre/best.pth
  ALL="$ALL exp_b4seq_s$S"
done

# ---- summary: seeds, ensembles, per mosaic CA ----
echo "===== summary $(date)"
if [ -f exp_b4seq_s42/gc_eval.log ] && [ -f exp_b4seq_s43/gc_eval.log ] && [ -f exp_b4seq_s44/gc_eval.log ]; then
  python ensemble_maps.py ens_seq3 exp_b4seq_s42 exp_b4seq_s43 exp_b4seq_s44 | tail -n 1
  ALL="$ALL exp_ens_seq3"
fi
bash b1_extra.sh $ALL exp_b3two_s42 exp_b3two_s43 exp_b3two_s44 exp_ens_two3 exp_b2unet_s42 exp_b2unet_s43 exp_b2unet_s44 exp_ens_unet3
python - <<'PY'
import re
from pathlib import Path
exps = ["exp_b4seq_s42", "exp_b4seq_s43", "exp_b4seq_s44", "exp_ens_seq3", "exp_b3two_s42", "exp_b3two_s43", "exp_b3two_s44", "exp_ens_two3"]
ca = {}
for l in open("ca_fast.txt") if Path("ca_fast.txt").exists() else []:
    m = re.match(r"\[(\S+)\.tif area 2%\] (\S+)\s+ca_\S+_prob.tif .*Accurately Located ([\d.]+)%", l)
    if m:
        ca[(m.group(2), m.group(1))] = float(m.group(3))        # last entry wins
mosaics = ["SoCAL_c270_-510", "NCAL_c-190_-40", "SoCAL_c170_-170", "SoCAL_c160_-150", "NCAL_c-180_-50", "SoCAL_c350_-570"]
print("\nper mosaic CA (2% area, 10 m), label grounded mosaics first, chance level (c350) and urban (c180) last")
print(f"{'experiment':16s} " + " ".join(f"{m[-9:]:>9s}" for m in mosaics))
for e in exps:
    row = [ca.get((e, m)) for m in mosaics]
    if any(v is not None for v in row):
        print(f"{e:16s} " + " ".join(f"{v:8.1f}%" if v is not None else "      n/a" for v in row))
PY
echo "ALL DONE $(date)"
