#!/bin/bash
# San Andreas trapezoid (2026-10-21): predict with the b5nohs seeds, average them, score, and make the review cards.
# The trapezoid was never used for training. Scores go to saf_eval.txt (pos = every certain line), cards to review_saf/.
# Usage (server, <work dir>/utah, fault_env):
#     python prep_saf.py ../saf               # once: dtm_box.tif, saf_eval.gpkg
#     bash saf_predict.sh                     # about 10 minutes
set -u
S=../saf
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
[ -f $S/ch/roughness.tif ] || { echo "missing $S/ch (run make_channels.py one $S/dem_05.tif $S/ch)"; exit 1; }
[ -f $S/dtm_box.tif ] && [ -f $S/saf_eval.gpkg ] || { echo "missing $S/dtm_box.tif or saf_eval.gpkg (run prep_saf.py)"; exit 1; }
SEEDS="exp_b5nohs_s42 exp_b5nohs_s43 exp_b5nohs_s44"
for d in $SEEDS; do
  [ -f $d/saf_prob.tif ] || PATCH=512 VIT_SIZE=504 python predict_region_v8.py $S/ch $d/saf $d/best.pth >> $d/predict_saf.log 2>&1 || { echo "$d: prediction failed"; exit 1; }
  rm -f $d/saf_bin.tif
done
python - <<'PY'
import numpy as np, rasterio
from pathlib import Path
srcs = [f"exp_b5nohs_s{s}/saf_prob.tif" for s in (42, 43, 44)]
acc = None
for p in srcs:
    with rasterio.open(p) as r:
        a = r.read(1).astype(np.float32)
        if acc is None: acc, prof = a, r.profile.copy()
        else: acc += a
acc /= len(srcs)
Path("exp_ens_nohs3").mkdir(exist_ok=True)
prof.update(dtype="float32", count=1, compress="lzw")
with rasterio.open("exp_ens_nohs3/saf_prob.tif", "w", **prof) as d: d.write(acc, 1)
print("exp_ens_nohs3/saf_prob.tif: mean of 3 seeds")
PY
DTM=$S/dtm_box.tif GPKG=$S/saf_eval.gpkg FIELD=eval CLASSES=pos PROB=saf_prob.tif OUT=saf_eval.txt \
  nice -n 19 python gc_class_recall.py $SEEDS exp_ens_nohs3 | grep within
SHOW_DTM=$S/dem_05.tif python review_cards.py exp_ens_nohs3/saf_prob.tif $S/dtm_box.tif $S/saf_eval.gpkg review_saf
echo "done: saf_eval.txt, review_saf/cards.html, review_saf/review.csv, review_saf/review_points.gpkg"
