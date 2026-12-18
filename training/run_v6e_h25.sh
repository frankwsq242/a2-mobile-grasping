#!/bin/bash
# The h25 student of run_v6e.sh, after the h5 one: one 2048-env distill takes 27 of the 5090's 32 GB, so a second
# one in parallel ran out of GPU memory at start-up (it died without an error message).
cd /root/work/fe/training
PY=/root/sm_venv/bin/python
until ls logs/a2_distill/*a2_v6e_h5/student_4999.pt > /dev/null 2>&1 && ! pgrep -f "[h]istory 5 " > /dev/null && ! pgrep -f "[r]un_v6e.sh" > /dev/null; do sleep 60; done
PYTHONPATH=.:.. $PY -m a2_supermimic.distill --teacher /root/work/ckpt/teacher_v6c.pt --num-envs 2048 --iterations 5000 \
  --recipe v6d --arm --history 25 --run-name a2_v6e_h25 > /root/work/distill_v6e_h25.log 2>&1
S=$(ls -d logs/a2_distill/*a2_v6e_h25 | tail -1)
echo "STUDENT h25 $S"
for cmd in "0.6 0 0" "0.2 0 0" "-0.3 0 0" "0 0.3 0" "0 0 1.0"; do
  read vx vy wz <<< "$cmd"
  echo "== v6e_h25_student cmd $vx $vy $wz"
  PYTHONPATH=.:.. $PY -m a2_supermimic.evaluate --checkpoint $S/student_4999.pt --recipe v2 --arm --vx=$vx --vy=$vy --wz=$wz --num-envs 512 2>&1 | grep "^EVAL"
done
echo V6E_H25_DONE
