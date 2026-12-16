#!/bin/bash
# Extra scores for the B1 backbone comparison, all area matched (2% predicted area, 10 m):
#   central Garlock whole box (eval_garlock_central.sh: GPU prediction once per model, then fast scoring)
#   California test mosaics (fast scorer per mosaic, length weighted mean; needs the ca_*_prob.tif that the
#   queue's eval_california.sh already wrote)
# then one table per experiment: Utah C, Utah B, CA weighted, central Garlock pos (all with gc_class_recall.py, exact 2% area).
# Usage (server, <work dir>/utah, fault_env):  bash b1_extra.sh exp_b1unet_s42 exp_wide512a_s42 [...]
# Safe next to a training run: scoring runs under nice; prediction uses the GPU for about 3 minutes per model.
set -u
CA=../california
LIST=exp_wide512a_s42/ca_eval_list.txt
# only experiments whose queue scoring is finished (ca_eval.txt is written last by eval_california.sh);
# an unfinished run has no final test_results.json / best.pth yet and its gc_prob.tif would go stale
done_exps=()
for d in "$@"; do
  if [ -f $d/ca_eval.txt ] && [ -f $d/test_results.json ]; then done_exps+=($d); else echo "$d: not finished yet (no ca_eval.txt), skipped"; fi
done
[ ${#done_exps[@]} -gt 0 ] || exit 1
set -- "${done_exps[@]}"
bash eval_garlock_central.sh "$@"
# Utah C and Utah B with the same exact area scorer (the queue's area_match.txt rounds the threshold, see gc_class_recall.py)
for d in "$@"; do
  [ -f $d/utahC_prob.tif ] && DTM=pilot_c/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
      PROB=utahC_prob.tif OUT=utah_fast.txt nice -n 19 python gc_class_recall.py $d | grep within
  [ -f $d/utahB_prob.tif ] && DTM=pilot_b/output_be.tif GPKG=utah_ri280_10k.gpkg FIELD=MappingConstraint CLASSES="Well Constrained" \
      PROB=utahB_prob.tif OUT=utah_fast.txt nice -n 19 python gc_class_recall.py $d | grep within
done
for d in "$@"; do
  [ -f $d/ca_eval_list.txt ] || continue
  while read m zone km; do
    [ -f $d/ca_${m}_prob.tif ] || { echo "$d: ca_${m}_prob.tif missing (run eval_california.sh first)"; continue; }
    DTM=$CA/ot_mosaic/$m.tif GPKG=$CA/cgs_ap_traces.gpkg FIELD=LINE_TYPE CLASSES="Accurately Located" \
      PROB=ca_${m}_prob.tif OUT=ca_fast.txt nice -n 19 python gc_class_recall.py $d | grep within
  done < $LIST
done
python - "$LIST" "$@" <<'PY'
import re, sys
from pathlib import Path
lst = sys.argv[1]; exps = sys.argv[2:]
km = {m: float(k) for m, z, k in (l.split() for l in open(lst) if l.strip())}
utah = {}
for l in open("utah_fast.txt") if Path("utah_fast.txt").exists() else []:
    m = re.match(r"\[\S+ area 2%\] (\S+)\s+(utah[BC])_prob.tif .*Well Constrained ([\d.]+)%", l)
    if m:
        utah[(m.group(1), m.group(2))] = float(m.group(3))          # last entry per experiment wins
ca = {}
for l in open("ca_fast.txt") if Path("ca_fast.txt").exists() else []:
    m = re.match(r"\[(\S+)\.tif area 2%\] (\S+)\s+ca_\S+_prob.tif .*Accurately Located ([\d.]+)%", l)
    if m and m.group(1) in km:
        ca[(m.group(2), m.group(1))] = float(m.group(3))
gc = {}
for l in open("gc_eval.txt") if Path("gc_eval.txt").exists() else []:
    m = re.match(r"\[dtm_box.tif area 2%\] (\S+)\s+gc_prob.tif .*within 10 m: pos ([\d.]+)%", l)
    if m:
        gc[m.group(1)] = float(m.group(2))
print(f"\n{'experiment':22s} {'Utah C':>7s} {'Utah B':>7s} {'CA':>7s} {'GC box':>7s}   (2% area, 10 m; CA = length weighted over {len(km)} mosaics)")
for e in exps:
    w = [(km[m], ca[(e, m)]) for m in km if (e, m) in ca]
    cav = sum(k * v for k, v in w) / sum(k for k, v in w) if w else None
    f = lambda v: f"{v:6.1f}%" if v is not None else "    n/a"
    print(f"{e:22s} {f(utah.get((e, 'utahC')))} {f(utah.get((e, 'utahB')))} {f(cav)} {f(gc.get(e))}"
          + ("" if len(w) == len(km) else f"   (CA: {len(w)}/{len(km)} mosaics)"))
PY
