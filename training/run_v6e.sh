#!/bin/bash
# v6e (5090): better blind students, same teacher. In Isaac the v6c teacher (height scan) climbs the 15 cm stairs of
# Section A in 20/20 seeded runs while its 5-frame blind student fails 1 in 5 (docs/hil.md): the gap is the student.
# Two students of the v6c teacher, distilled under recipe v6d physics (friction on legs and body, so a shin that
# catches a stair edge is part of what the student must handle; 0-30 ms delay), one after the other (one distill
# takes 27 of the 5090's 32 GB; run_v6e_h25.sh is the second one of this run):
#   v6e_h5:  5 frames (0.1 s), as v6c - isolates the physics change
#   v6e_h25: 25 frames (0.5 s) - enough to notice it is on a flight of stairs after the first riser
# then the stairs and nav evaluation table (arm = AIRBOT Play + G2).
cd /root/work/fe/training
PY=/root/sm_venv/bin/python
T=/root/work/ckpt/teacher_v6c.pt
for h in 5 25; do
  PYTHONPATH=.:.. $PY -m a2_supermimic.distill --teacher $T --num-envs 2048 --iterations 5000 --recipe v6d --arm \
    --history $h --run-name a2_v6e_h$h > /root/work/distill_v6e_h$h.log 2>&1
done
for h in 5 25; do
  S=$(ls -d logs/a2_distill/*a2_v6e_h$h | tail -1)
  echo "STUDENT h$h $S"
  for cmd in "0.6 0 0" "0.2 0 0" "-0.3 0 0" "0 0.3 0" "0 0 1.0"; do
    read vx vy wz <<< "$cmd"
    echo "== v6e_h${h}_student cmd $vx $vy $wz"
    PYTHONPATH=.:.. $PY -m a2_supermimic.evaluate --checkpoint $S/student_4999.pt --recipe v2 --arm --vx=$vx --vy=$vy --wz=$wz --num-envs 512 2>&1 | grep "^EVAL"
  done
done
echo V6E_ALL_DONE
