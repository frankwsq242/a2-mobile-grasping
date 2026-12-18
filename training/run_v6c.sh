#!/bin/bash
# v6c (5090 server): the v6b teacher fine-tuned on recipe v6c (v6 + a narrow tracking term for nav commands, so
# back-off and side-step pay off), the blind student under the full 0-30 ms delay, then the evaluation table.
set -e
cd /root/work/fe_v5/training
PY=/root/sm_venv/bin/python
V6B=/root/work/fe_v5/teacher_v6b.pt  # uploaded from the local backup (runs/a2_v6b/teacher.pt)
PYTHONPATH=. $PY -m a2_supermimic.ppo --num-envs 2048 --iterations 3000 --recipe v6c --arm --run-name a2_ppo_v6c_arm \
  --resume $V6B
T=$(ls -d logs/a2_ppo/*a2_ppo_v6c_arm | tail -1); CK=$(ls $T/model_*.pt | sort -V | tail -1)
echo "TEACHER $CK"
PYTHONPATH=. $PY -m a2_supermimic.distill --teacher $CK --num-envs 2048 --iterations 3000 --recipe v6 --arm --run-name a2_v6c
S=$(ls -d logs/a2_distill/*a2_v6c | tail -1)
echo "STUDENT $S"
for c in "v6c_student $S/student_2999.pt" "v6c_teacher $CK"; do
  set -- $c
  for cmd in "0.6 0 0" "0 0 0" "0.2 0 0" "-0.3 0 0" "0 0.3 0" "0 0 1.0" "0.4 0 0.8"; do
    read vx vy wz <<< "$cmd"
    echo "== $1 cmd $vx $vy $wz"
    PYTHONPATH=. $PY -m a2_supermimic.evaluate --checkpoint $2 --recipe v2 --arm --vx=$vx --vy=$vy --wz=$wz --num-envs 512 2>&1 | grep "^EVAL"
  done
done
echo V6C_ALL_DONE
