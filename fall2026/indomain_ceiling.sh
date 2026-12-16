#!/bin/bash
# In domain ceiling: score a model on Utah B (inside the training area) with the same area matched metric as
# Utah C. Low on B as well -> capacity or labels; high on B, low on C -> generalization.
# Usage (server, <work dir>/utah, fault_env):  bash indomain_ceiling.sh exp_wide512a_s42 [AREA %] [PATCH px]
set -u
d=$1; A=${2:-2}; P=${3:-512}
for f in pilot_b/output_be.tif pilot_b/ch/hillshade.tif $d/best.pth; do
  [ -f $f ] || { echo "missing $f"; exit 1; }
done
V=$([ "$P" = 512 ] && echo 504 || echo 252)
[ -f $d/utahB_prob.tif ] || PATCH=$P VIT_SIZE=$V python predict_region_v8.py pilot_b/ch $d/utahB $d/best.pth >> $d/predict.log 2>&1
echo "Utah B (training area):"
AREA=$A DTM=pilot_b/output_be.tif PROB=utahB_prob.tif TAG=B_ python area_match.py $d | tail -n 1
echo "Utah C (held out):"
AREA=$A python area_match.py $d | tail -n 1
