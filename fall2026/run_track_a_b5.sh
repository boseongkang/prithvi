#!/bin/bash
# Track A on the new baseline (2026-10-20): did b5nohs (no hillshade input) find another shortcut once the 315 degree
# lighting cue was removed? Geirhos et al. 2020, section 6.3 (principle of least effort): blocking one easy cue can
# push the model to the next easiest one. Same tests as run_track_a.sh, inference only, on exp_b5nohs_s42..44:
#   channel groups replaced by their mean (all 15 coalitions; the hillshade ones double as a pipeline check, since
#   the model replaces channel 0 by a constant itself, mean_h must reproduce orig exactly and the h Shapley value is 0)
#   aspect vector rotated 90 and 180 degrees, whole terrain rotated (8 dihedral views), slope stratified false
#   positives for every seed and ens_nohs3. Hillshade azimuth variants are skipped: the model does not read them.
# Pre registered reading (same rule as 2026-10-19): |delta| >= max(3 pp, 2 x seed sd), same sign in both regions.
#   another shortcut  = a channel or rotation dependence that b3two did not have, or the slope enrichment of the
#                       false positives rising above b3two (box 10 to 20 deg bin 1.2 to 2.3x, Utah 1.5 to 2.4x)
#   no new shortcut   = slope and aspect carry the score, roughness near 0, whole terrain rotation within noise
# Run from <work dir>/utah with fault_env (about 2.5 hours, GPU):
#     nohup bash run_track_a_b5.sh > track_a_b5.log 2>&1 &
set -u
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
SEEDS="exp_b5nohs_s42 exp_b5nohs_s43 exp_b5nohs_s44"
for d in $SEEDS exp_ens_nohs3; do [ -f $d/gc_prob.tif ] && [ -f $d/utahC_prob.tif ] || { echo "$d: gc_prob.tif or utahC_prob.tif missing"; exit 1; }; done
for d in $SEEDS; do grep -q '"drop_hs": true' $d/test_results.json || { echo "$d is not a DROP_HS model"; exit 1; }; done
[ -f ../garlock_central/variants/variants.txt ] && [ -f pilot_c/variants/variants.txt ] || { echo "variant folders missing (run_track_a.sh builds them)"; exit 1; }
export ONLY="orig mean_h mean_s mean_a mean_r mean_hs mean_ha mean_hr mean_sa mean_sr mean_ar mean_hsa mean_hsr mean_har mean_sar mean_hsar aspect_rot090 aspect_rot180"
echo "===== track A on b5nohs start $(date)"
for R in gc utahC; do
  bash shortcut_run.sh $R $SEEDS
  bash view_test.sh $R $SEEDS
  python shortcut_ledger.py $R $SEEDS > shortcut_ledger_${R}_b5.txt
  echo "----- $R ledger"; cat shortcut_ledger_${R}_b5.txt
done
unset ONLY
OUT=slope_strata_gc_b5.txt nice -n 19 python slope_strata.py $SEEDS exp_ens_nohs3
DTM=pilot_c/output_be.tif SLOPE=pilot_c/ch/slope.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
  PROB=utahC_prob.tif OUT=slope_strata_utahC_b5.txt nice -n 19 python slope_strata.py $SEEDS exp_ens_nohs3
echo "----- per view tables"; grep -A5 "per view" track_a_b5.log | grep -E "per view|experiment|b5nohs"
echo "===== track A on b5nohs done $(date)"
