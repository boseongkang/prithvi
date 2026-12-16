#!/bin/bash
# Overnight queue (2026-10-22), two parts, one after the other:
#  1. snap_sweep.sh: inference only diagnosis of the flat terrain collapse (selection vs trajectory), about 3 to 4 hours
#  2. b5nohs seeds 45 and 46 with the unchanged B5 recipe (run_queue_b5.sh with only the seed list changed).
#     Measurement, not a new arm: how often does a run collapse on flat ground (2 of 3 so far), and what do 5 seeds
#     give as an ensemble (ens_nohs5). No adoption rule tonight: the deliverable stays ens_nohs3 until the results
#     are read; a later switch would follow the 10-20 rule (Utah C + CA, central Garlock reported only).
# Run from <work dir>/utah with fault_env:
#     nohup bash overnight_1022.sh > overnight_1022.log 2>&1 &
set -u
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first"; exit 1;; esac
for f in snap_sweep.sh snap_summary.py run_queue_b5.sh slope_strata.py ensemble_maps.py b1_extra.sh; do
  [ -f $f ] || { echo "missing $f"; exit 1; }
done
echo "===== overnight start $(date)"
bash snap_sweep.sh
echo "===== part 2: seeds 45 46 $(date)"
sed 's/^for S in 42 43 44; do$/for S in ${SEEDS:-42 43 44}; do/' run_queue_b5.sh > run_queue_b5_more.sh
grep -q 'SEEDS:-42 43 44' run_queue_b5_more.sh || { echo "seed loop not found in run_queue_b5.sh"; exit 1; }
SEEDS="45 46" bash run_queue_b5_more.sh
if [ -f exp_b5nohs_s45/gc_eval.log ] && [ -f exp_b5nohs_s46/gc_eval.log ]; then
  python ensemble_maps.py ens_nohs5 exp_b5nohs_s42 exp_b5nohs_s43 exp_b5nohs_s44 exp_b5nohs_s45 exp_b5nohs_s46 | tail -n 1
  bash b1_extra.sh exp_b5nohs_s45 exp_b5nohs_s46 exp_ens_nohs5 exp_ens_nohs3
  OUT=slope_strata_gc_b5.txt nice -n 19 python slope_strata.py exp_b5nohs_s45 exp_b5nohs_s46 exp_ens_nohs5 > /dev/null
  DTM=pilot_c/output_be.tif SLOPE=pilot_c/ch/slope.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
    PROB=utahC_prob.tif OUT=slope_strata_utahC_b5.txt nice -n 19 python slope_strata.py exp_b5nohs_s45 exp_b5nohs_s46 exp_ens_nohs5 > /dev/null
  echo "----- box flat (0 to 5 deg) for all b5nohs runs"
  grep -E "^\[|pred%|recall" slope_strata_gc_b5.txt | grep -A2 "b5nohs_s4[56]\|ens_nohs5"
fi
echo "===== overnight done $(date)"
