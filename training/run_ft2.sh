#!/bin/bash
# ft2: ft1 with the action std floored at 0.2 (ft1 shrank it to 0.11 and degraded after ~1500 it).
cd /root/work/fe/training
S=$(ls -d logs/a2_distill/*a2_v6e_h5 | tail -1)/student_4999.pt
PYTHONPATH=. /root/sm_venv/bin/python -m a2_supermimic.finetune --student $S --teacher /root/work/ckpt/teacher_v6c.pt \
  --num-envs 2048 --iterations 3000 --recipe v6d --arm --min-std 0.2 --run-name a2_ft2
L=$(ls -d logs/a2_finetune/*a2_ft2 | tail -1)
for c in "0.2 0 0" "0.5 0 0" "0.8 0 0"; do
  set -- $c
  echo "== ft2 cmd $c"
  PYTHONPATH=. /root/sm_venv/bin/python -m a2_supermimic.evaluate --checkpoint $L/student_2999.pt --recipe v2 --arm --vx=$1 --vy=$2 --wz=$3 --num-envs 512 2>&1 | grep -v Warn | tail -3
done
echo FT2_DONE
