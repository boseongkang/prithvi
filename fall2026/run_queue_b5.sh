#!/bin/bash
# B5 (2026-10-19): the b3two recipe without the hillshade channel (DROP_HS=1: channel 0 is the constant 0.5 in
# training, validation and inference). One variable against b3two.
# Why: Track A (shortcut ledger, 3 seeds, central Garlock box and Utah C) found the hillshade reading tied to the
# 315 degree lighting: recomputing the hillshade at another azimuth cost up to 42 points (Utah C, azimuth 90) while
# lighting parallel to the strike, where the hillshade carries no scarp contrast, cost nothing in either region.
# So the model finds scarps from slope and aspect and uses the hillshade as a lighting specific cue. A hillshade is a
# fixed function of the slope and aspect channels (same Horn gradient), so dropping it removes no information,
# only the cue whose value depends on the strike of the fault relative to the fixed lighting.
# Control: exp_b3two_s42..44 (3 seed means Utah C 51.1 / Utah B 63.1 / CA 37.1).
# Pass rule (fixed before the run; Utah C and CA decide, central Garlock is reported only):
#   adopt      Utah C 3 seed mean >= 48.1 and CA 3 seed mean >= 34.1 (each within 3 points of b3two) ->
#              b5nohs becomes the design baseline; the lighting dependence is gone by construction
#   inconclusive  one of them between 3 and 5 points below -> two more seeds (45, 46) before deciding
#   reject     Utah C < 46.1 or CA < 32.1 (more than 5 points below) -> keep b3two; next is the random azimuth
#              hillshade augmentation (needs the per source normalization statistics saved next to the patches)
# Needs: train_dino_next.py ac587e1c or later (DROP_HS), predict_region_v8.py 3fe0fa96 or later, the B3 files.
# Run on the server from <work dir>/utah with fault_env active:
#     nohup bash run_queue_b5.sh > queue_b5.log 2>&1 &
set -u
G=../garlock_ground
CA=../california/patches_ca_p512
echo "===== queue start $(date)"
case "$(command -v python)" in *fault_env*) ;; *) echo "python is not the fault_env one ($(command -v python)); run: source ~/fault-pipeline/fault_env/bin/activate"; exit 1;; esac
[ -f $CA/exclude_gc.npy ] || { echo "missing $CA/exclude_gc.npy"; exit 1; }
for S in 42 43 44; do [ -f exp_b3two_s$S/gc_eval.log ] || { echo "control exp_b3two_s$S not finished"; exit 1; }; done
grep -q 'DROP_HS' train_dino_next.py || { echo "train_dino_next.py has no DROP_HS (need ac587e1c or later)"; exit 1; }
grep -q 'DROP_HS' predict_region_v8.py || { echo "predict_region_v8.py has no DROP_HS (need 3fe0fa96 or later)"; exit 1; }
export USE_UTAH=1 SELECT=hmean VIT_SIZE=504 BATCH_SIZE=16 STEPS=600 GARLOCK_DIR=../patches_wgf_p512 \
       UTAH_DIR=patches_utahW_p512 AUG_ASPECT=1 THRESH_MIN=0.01 THRESH_MAX=0.97 \
       NUM_WORKERS=${NUM_WORKERS:-6} WARMUP_STEPS=600 EMA_DECAY=0.999 \
       VAL_METRIC=area VAL_AREA=2 SEL_TOL_PX=20 \
       ARCH=unet_r34 UNET_PRETRAINED=1 ENC_LR_MULT=0.3 \
       COARSE_DIR=$CA COARSE_EXCLUDE=$CA/exclude_gc.npy COARSE_MAX=0 N_HEADS=2

train () {   # usage: train <exp dir> VAR=value ...   (training only; retries a start up CUDA out of memory)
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

score () {   # same as run_queue_b3.sh; predict_region_v8.py reads drop_hs from the checkpoint's config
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
  if [ ! -f $d/test_results.json ]; then
    if [ -f $d/snap_ep12.pth ]; then echo "training already finished (snap_ep12.pth), evaluation only"; else
      if ! train $d "$@"; then echo "train FAILED: $name (see $d.log)"; return 1; fi
    fi
    grep -E "^coarse:|expected batch|^sampler|^done in" $d.log
    grep "\*saved\*" $d.log | tail -n 1
    if ! evalonly $d "$@"; then echo "eval FAILED: $name (see $d.eval.log)"; return 1; fi
  fi
  grep -q '"drop_hs": true' $d/test_results.json || echo "WARNING: $d/test_results.json does not record drop_hs true"
  score $d $name
  echo "===== $name done $(date)"
}
ALL=""
for S in 42 43 44; do
  run b5nohs_s$S SEED=$S DROP_HS=1 COARSE_MODE=quota QUOTA_C=0.5 FIXED_EPOCHS=12 SNAP_EVERY=2
  ALL="$ALL exp_b5nohs_s$S"
done

# ---- summary: seeds, ensemble, per mosaic CA, the pass rule ----
echo "===== summary $(date)"
if [ -f exp_b5nohs_s42/gc_eval.log ] && [ -f exp_b5nohs_s43/gc_eval.log ] && [ -f exp_b5nohs_s44/gc_eval.log ]; then
  python ensemble_maps.py ens_nohs3 exp_b5nohs_s42 exp_b5nohs_s43 exp_b5nohs_s44 | tail -n 1
  ALL="$ALL exp_ens_nohs3"
fi
bash b1_extra.sh $ALL exp_b3two_s42 exp_b3two_s43 exp_b3two_s44 exp_ens_two3 exp_ens_mix6
python - <<'PY'
import re
from pathlib import Path
exps = ["exp_b5nohs_s42", "exp_b5nohs_s43", "exp_b5nohs_s44", "exp_ens_nohs3", "exp_b3two_s42", "exp_b3two_s43", "exp_b3two_s44", "exp_ens_two3", "exp_ens_mix6"]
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
utah = {}
for l in open("utah_fast.txt") if Path("utah_fast.txt").exists() else []:
    m = re.match(r"\[\S+ area 2%\] (\S+)\s+utahC_prob.tif .*Well Constrained ([\d.]+)%", l)
    if m:
        utah[m.group(1)] = float(m.group(2))
km = {m: float(k) for m, z, k in (l.split() for l in open("exp_b3two_s42/ca_eval_list.txt") if l.strip())} if Path("exp_b3two_s42/ca_eval_list.txt").exists() else {}
def cav(e):
    w = [(km[m], ca[(e, m)]) for m in km if (e, m) in ca]
    return sum(k * v for k, v in w) / sum(k for k, v in w) if w and len(w) == len(km) else None
u = [utah.get(f"exp_b5nohs_s{s}") for s in (42, 43, 44)]; c = [cav(f"exp_b5nohs_s{s}") for s in (42, 43, 44)]
if all(v is not None for v in u + c):
    mu, mc = sum(u) / 3, sum(c) / 3
    verdict = "ADOPT" if mu >= 48.1 and mc >= 34.1 else ("REJECT" if mu < 46.1 or mc < 32.1 else "INCONCLUSIVE: run seeds 45 and 46")
    print(f"\nB5 rule: Utah C 3 seed mean {mu:.1f} (b3two 51.1), CA {mc:.1f} (b3two 37.1) -> {verdict}")
PY
echo "ALL DONE $(date)"
