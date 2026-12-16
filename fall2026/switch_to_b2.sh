#!/bin/bash
# Waits until b1unet_s43 (40 epoch run, almost done) is finished and scored, then stops the B1 queue before
# b1dino_s43 (about 10 hours) gets going, removes that unfinished run's folder, and starts the B2 queue.
# Usage (server, <work dir>/utah, fault_env):  nohup bash switch_to_b2.sh > switch.log 2>&1 &
# Check:  cat switch.log ; tail -3 queue_b2.log
set -u
while ! grep -q "b1unet_s43 done" queue_b1.log; do
  if grep -q "train FAILED: b1unet_s43" queue_b1.log; then echo "b1unet_s43 failed, stopping the B1 queue anyway"; break; fi
  sleep 60
done
pkill -f run_queue_b1.sh; sleep 3
pkill -f train_dino_next.py; sleep 15
if pgrep -af train_dino_next.py; then echo "WARNING: a training process is still alive, B2 not started"; exit 1; fi
rm -rf exp_b1dino_s43 exp_b1dino_s43.log
echo "B1 queue stopped $(date)"
nohup bash run_queue_b2.sh > queue_b2.log 2>&1 &
echo "B2 queue started $(date), pid $!"
