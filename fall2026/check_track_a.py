"""Track A resume check (2026-10-19): after a disconnect or a kill, remove every half written output so that
run_track_a.sh (whose steps skip what exists) rebuilds exactly the missing pieces, then print what is done.

What counts as complete:
  variant folders        <variants>/variants.txt exists (channel_variants.py writes it last); otherwise the
                         whole folder is removed and rebuilt (box about 7 minutes)
  variant maps           "saved <path>" line in <exp>/shortcut_<region>/predict.log (predict_region_v8.py prints
                         it after the file is closed); a map without that line is removed
  TTA maps               "saved <exp>/<region>_tta_std.tif" in <exp>/predict_tta.log
  slope break maps       "exp_slopebreak_4/<name>: |profile curvature|" line in track_a.log (written last)
Scores (shortcut_<region>.txt, slope_strata_*.txt) are append only; a rerun adds lines and the ledger takes the
last one per (experiment, variant). Run from <work dir>/utah:  python check_track_a.py
"""
import re
import shutil
from pathlib import Path

SEEDS = ["exp_b3two_s42", "exp_b3two_s43", "exp_b3two_s44"]
REGIONS = {"gc": ("../garlock_central/variants", "gc"), "utahC": ("pilot_c/variants", "utahC")}
log = Path("track_a.log").read_text() if Path("track_a.log").exists() else ""
removed = 0


def rm(p):
    global removed
    p = Path(p)
    if p.is_dir():
        shutil.rmtree(p)
    elif p.exists():
        p.unlink()
    else:
        return
    removed += 1
    print(f"  removed half written {p}")


for R, (var, name) in REGIONS.items():
    print(f"== {R}")
    v = Path(var)
    if v.exists() and not (v / "variants.txt").exists():
        rm(v)
    nvar = len((v / "variants.txt").read_text().split()) if (v / "variants.txt").exists() else 0
    noh = (v / "aspect_rot180_noh" / "roughness.tif").exists()
    print(f"  variants: {nvar} folders" + (" (with the _noh pair)" if noh else " (without the _noh pair)") if nvar else "  variants: not built")
    scored = Path(f"shortcut_{R}.txt").read_text() if Path(f"shortcut_{R}.txt").exists() else ""
    for d in SEEDS:
        sd = Path(d) / f"shortcut_{R}"
        plog = sd / "predict.log"
        saved = set(re.findall(r"saved (\S+_prob\.tif)", plog.read_text())) if plog.exists() else set()
        maps = sorted(sd.glob("*_prob.tif"))
        for p in maps:
            if str(p) not in saved:
                rm(p)
        ok = [p for p in maps if str(p) in saved]
        n_scored = len(set(re.findall(rf"\] {d}\s+shortcut_{R}/(\S+)_prob\.tif ", scored)))
        print(f"  {d}: {len(ok)} maps predicted, {n_scored} variants scored")
    d = Path(SEEDS[0])
    tl = d / "predict_tta.log"
    ttxt = tl.read_text() if tl.exists() else ""
    tta_ok = f"saved {d}/{name}_tta_std.tif" in ttxt
    if (d / f"{name}_tta_prob.tif").exists() and not tta_ok:
        rm(d / f"{name}_tta_prob.tif"); rm(d / f"{name}_tta_std.tif")
    print(f"  TTA (seed 42): {'done' if tta_ok else 'not done'}")
    sb_ok = re.search(rf"exp_slopebreak_4/{name}_prob\.tif: \|profile curvature\|", log) is not None
    if not sb_ok:
        for p in Path(".").glob(f"exp_slopebreak_*/{name}_prob.tif"):
            rm(p)
    print(f"  slope break baseline: {'done' if sb_ok else 'not done'}")
    print(f"  slope strata: {'done' if Path(f'slope_strata_{R}.txt').exists() else 'not done'} | ledger: "
          f"{'written' if Path(f'shortcut_ledger_{R}.txt').exists() else 'not written'}")
print(f"{removed} half written outputs removed" if removed else "nothing half written found")
print("box stage finished" if "===== box done" in log else "box stage not finished", "|",
      "track A finished" if "===== track A done" in log else "track A not finished")
