#!/bin/bash
# v6d (5090): the v6c teacher fine-tuned with friction on the legs and body (recipe v6d: v6c + condim 3 shins /
# thighs / body, friction 0.2-1.0), the blind student under the same physics and delay, then the stairs and nav
# evaluation table (arm = AIRBOT Play + G2).
set -e
cd /root/work/fe/training
PY=/root/sm_venv/bin/python
PYTHONPATH=.:.. $PY -m a2_supermimic.ppo --num-envs 2048 --iterations 2000 --recipe v6d --arm --run-name a2_ppo_v6d_arm \
  --resume /root/work/ckpt/teacher_v6c.pt
T=$(ls -d logs/a2_ppo/*a2_ppo_v6d_arm | tail -1); CK=$(ls $T/model_*.pt | sort -V | tail -1)
echo "TEACHER $CK"
PYTHONPATH=.:.. $PY -m a2_supermimic.distill --teacher $CK --num-envs 2048 --iterations 3000 --recipe v6d --arm --run-name a2_v6d
S=$(ls -d logs/a2_distill/*a2_v6d | tail -1)
echo "STUDENT $S"
for c in "v6d_student $S/student_2999.pt" "v6d_teacher $CK"; do
  set -- $c
  for cmd in "0.6 0 0" "0.2 0 0" "-0.3 0 0" "0 0.3 0" "0 0 1.0"; do
    read vx vy wz <<< "$cmd"
    echo "== $1 cmd $vx $vy $wz"
    PYTHONPATH=.:.. $PY -m a2_supermimic.evaluate --checkpoint $2 --recipe v2 --arm --vx=$vx --vy=$vy --wz=$wz --num-envs 512 2>&1 | grep "^EVAL"
  done
done
echo V6D_ALL_DONE
