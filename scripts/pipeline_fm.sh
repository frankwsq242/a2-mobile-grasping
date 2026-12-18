#!/bin/bash
# Written for our training server (paths under /root/work and /root/act); adjust them to your setup.
source /root/work/atec_env.sh
A=$ATEC_DATA/act
cd ${REPO:-/root/work/manip-learning}
echo "$(date) converting"
rm -rf $A/lerobot/rind_isaac_cw100_same
$LEROBOT_PY -m manip_act.to_lerobot $A/isaac_demos_cw100 $A/lerobot/rind_isaac_cw100_same --same_size > $A/convert_cw100_same.log 2>&1 || { tail -5 $A/convert_cw100_same.log; echo FAILED; exit 1; }
grep "^kept" $A/convert_cw100_same.log
echo "$(date) smoke"
rm -rf /tmp/fm_smoke; STEPS=20 OUT=/tmp/fm_smoke /root/work/train_fm.sh > /root/work/fm_smoke.log 2>&1 || { tail -8 /root/work/fm_smoke.log; echo FAILED; exit 1; }
echo "$(date) training"
/root/work/train_fm.sh > $A/train_fm.log 2>&1
tail -3 $A/train_fm.log
