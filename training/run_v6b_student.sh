#!/bin/bash
# v6b student: the blind student distilled from the v6b teacher (recipe v6: mixed commands, displacement
# curriculum, 0-30 ms leg actuator delay from the start) under the same delay, then the evaluation table.
set -e
cd /root/work/fe_v5/training
PY=/root/sm_venv/bin/python
CK=$(grep "^TEACHER" /root/work/train_v6b.log | cut -d" " -f2)
PYTHONPATH=. $PY -m a2_supermimic.distill --teacher $CK --num-envs 2048 --iterations 3000 --recipe v6 --arm --run-name a2_v6b
S=$(ls -d logs/a2_distill/*a2_v6b | tail -1)
echo "STUDENT $S"
for cmd in "0.6 0 0" "0 0 0" "0.2 0 0" "-0.3 0 0" "0 0.3 0" "0 0 1.0" "0.4 0 0.8"; do
  read vx vy wz <<< "$cmd"
  echo "== v6b_student cmd $vx $vy $wz"
  PYTHONPATH=. $PY -m a2_supermimic.evaluate --checkpoint $S/student_2999.pt --recipe v2 --arm --vx=$vx --vy=$vy --wz=$wz --num-envs 512 2>&1 | grep "^EVAL"
done
echo V6B_STUDENT_DONE
