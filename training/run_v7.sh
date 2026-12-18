#!/bin/bash
# v7 (5090 server): v6 in two stages. Stage 1 (v7a): the v4 teacher learns the nav skills (60 % forward / 40 % nav
# commands, displacement curriculum) without delay. Stage 2 (v7b): from v7a, the 0-30 ms leg actuator delay ramps
# in over 1000 iterations; then the blind student under the full delay. Evaluations after each stage (same table
# as v5 / v6). First: let v6b's teacher (delay from the start) finish, skip its student, evaluate it for comparison.
set -e
cd /root/work/fe_v5/training
PY=/root/sm_venv/bin/python
evaluate() {  # name checkpoint
  for cmd in "0.6 0 0" "0 0 0" "0.2 0 0" "-0.3 0 0" "0 0.3 0" "0 0 1.0" "0.4 0 0.8"; do
    read vx vy wz <<< "$cmd"
    echo "== $1 cmd $vx $vy $wz"
    PYTHONPATH=. $PY -m a2_supermimic.evaluate --checkpoint $2 --recipe v2 --arm --vx=$vx --vy=$vy --wz=$wz --num-envs 512 2>&1 | grep "^EVAL"
  done
}
until grep -q "^TEACHER" /root/work/train_v6b.log; do sleep 30; done
pkill -f "bash ./run_v6b.sh" || true; pkill -f "run-name a2_v6b" || true; sleep 20
V6B=$(grep "^TEACHER" /root/work/train_v6b.log | cut -d" " -f2)
evaluate v6b_teacher $V6B
PYTHONPATH=. $PY -m a2_supermimic.ppo --num-envs 2048 --iterations 5000 --recipe v7a --arm --run-name a2_ppo_v7a_arm \
  --resume /root/work/fe_v5/teacher_v4.pt
A=$(ls -d logs/a2_ppo/*a2_ppo_v7a_arm | tail -1); CKA=$(ls $A/model_*.pt | sort -V | tail -1)
echo "TEACHER_A $CKA"
evaluate v7a_teacher $CKA
PYTHONPATH=. $PY -m a2_supermimic.ppo --num-envs 2048 --iterations 2000 --recipe v7b --arm --run-name a2_ppo_v7b_arm \
  --resume $CKA
B=$(ls -d logs/a2_ppo/*a2_ppo_v7b_arm | tail -1); CKB=$(ls $B/model_*.pt | sort -V | tail -1)
echo "TEACHER_B $CKB"
PYTHONPATH=. $PY -m a2_supermimic.distill --teacher $CKB --num-envs 2048 --iterations 3000 --recipe v6 --arm --run-name a2_v7
S=$(ls -d logs/a2_distill/*a2_v7 | tail -1)
echo "STUDENT $S"
evaluate v7_student $S/student_2999.pt
evaluate v7b_teacher $CKB
echo V7_ALL_DONE
