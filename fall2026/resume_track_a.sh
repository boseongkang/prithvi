#!/bin/bash
# Resume Track A after a disconnect, a reboot or a kill (2026-10-19). Run from <work dir>/utah with fault_env:
#     bash resume_track_a.sh
# If run_track_a.sh (or one of its python steps) is still alive, says so and exits: a nohup job survives an SSH
# disconnect. Otherwise removes half written outputs (check_track_a.py) and relaunches run_track_a.sh, which
# skips everything already done; the log is appended to track_a.log.
set -u
alive=$(pgrep -af "bash run_track_a.sh|bash shortcut_run.sh|predict_region_v8.py|gc_class_recall.py|slope_strata.py|slope_break_baseline.py|channel_variants.py|shortcut_ledger.py" | grep -v pgrep)
if [ -n "$alive" ]; then
  echo "still running, nothing to do:"; echo "$alive"; echo; tail -n 3 track_a.log; exit 0
fi
case "$(command -v python)" in *fault_env*) ;; *) echo "activate fault_env first: source ~/fault-pipeline/fault_env/bin/activate"; exit 1;; esac
echo "not running; last log lines:"; tail -n 3 track_a.log; echo
python check_track_a.py || exit 1
if grep -q "===== track A done" track_a.log; then echo "track A already finished; nothing to relaunch"; exit 0; fi
nohup bash run_track_a.sh >> track_a.log 2>&1 &
echo "relaunched run_track_a.sh (pid $!); follow with: tail -f track_a.log"
