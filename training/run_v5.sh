#!/bin/bash
# v5 (on the 5090 server): PPO teacher fine-tuned on recipe nav (stand, creep, back off, side-step, turn on the spot)
# with the PiPER arm, from the v4 teacher; then the blind student distilled from it on the same task.
set -e
cd /root/work/fe_v5/training
PY=/root/sm_venv/bin/python
PYTHONPATH=. $PY -m a2_supermimic.ppo --num-envs 2048 --iterations 3000 --recipe nav --arm --run-name a2_ppo_nav_arm \
  --resume /root/work/fe_v5/teacher_v4.pt
T=$(ls -d logs/a2_ppo/*a2_ppo_nav_arm | tail -1)
CK=$(ls $T/model_*.pt | sort -V | tail -1)
echo "TEACHER $CK"
PYTHONPATH=. $PY -m a2_supermimic.distill --teacher $CK --num-envs 2048 --iterations 3000 --recipe nav --arm --run-name a2_v5
S=$(ls -d logs/a2_distill/*a2_v5 | tail -1)
echo "STUDENT $S"
