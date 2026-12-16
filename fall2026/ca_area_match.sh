#!/bin/bash
# Area matched comparison on the California test mosaics (same predicted area for every model).
# Uses the mosaics already predicted by eval_california.sh (ca_eval_list.txt of the FIRST exp).
# Usage (server, <work dir>/utah, fault_env):
#     bash ca_area_match.sh exp_wide512a_s42 exp_wide512ca4k_s42
# Env: AREAS (default "0.5 1 2")
set -u
CA=../california
for A in ${AREAS:-0.5 1 2}; do
  while read m zone km; do
    echo "== $m $zone ${km} km area $A%"
    AREA=$A DTM=$CA/ot_mosaic/$m.tif PROB=ca_${m}_prob.tif TAG=ca_${m}_ \
    FIELD=LINE_TYPE VALUE="Accurately Located" GPKG=$CA/cgs_ap_traces.gpkg \
      python area_match.py "$@" | grep detected
  done < $1/ca_eval_list.txt
done | tee ca_area_match.txt
