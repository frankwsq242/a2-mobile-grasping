#!/bin/bash
# v6b (5090 server): PPO teacher fine-tuned from v4 on recipe v6 (60 % forward / 40 % nav commands, forward-time displacement
# curriculum, 0-30 ms leg actuator delay) with the PiPER arm; then the blind student on the same task; then the
# same evaluation table as v5 (stairs at 0.6 m/s + navigation commands).
set -e
cd /root/work/fe_v5/training
PY=/root/sm_venv/bin/python
PYTHONPATH=. $PY -m a2_supermimic.ppo --num-envs 2048 --iterations 3000 --recipe v6 --arm --run-name a2_ppo_v6b_arm \
  --resume /root/work/fe_v5/teacher_v4.pt
T=$(ls -d logs/a2_ppo/*a2_ppo_v6b_arm | tail -1)
CK=$(ls $T/model_*.pt | sort -V | tail -1)
echo "TEACHER $CK"
PYTHONPATH=. $PY -m a2_supermimic.distill --teacher $CK --num-envs 2048 --iterations 3000 --recipe v6 --arm --run-name a2_v6b
S=$(ls -d logs/a2_distill/*a2_v6b | tail -1)
echo "STUDENT $S"
for c in "v6b_student $S/student_2999.pt" "v6b_teacher $CK"; do
  set -- $c
  for cmd in "0.6 0 0" "0 0 0" "0.2 0 0" "-0.3 0 0" "0 0.3 0" "0 0 1.0" "0.4 0 0.8"; do
    read vx vy wz <<< "$cmd"
    echo "== $1 cmd $vx $vy $wz"
    PYTHONPATH=. $PY -m a2_supermimic.evaluate --checkpoint $2 --recipe v2 --arm --vx=$vx --vy=$vy --wz=$wz --num-envs 512 2>&1 | grep "^EVAL"
  done
done
echo V6B_ALL_DONE
