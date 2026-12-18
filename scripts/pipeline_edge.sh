#!/bin/bash
# Written for our training server (paths under /root/work and /root/act); adjust them to your setup.
source /root/work/atec_env.sh
A=$ATEC_DATA/act
cd ${REPO:-/root/work/manip-learning}
echo "$(date) recording edge"
CUDA_VISIBLE_DEVICES=0 $ISAAC_PY -m manip_act.isaac_record --headless --enable_cameras --episodes 50 --videos 3 --recovery 0.3 \
  --seed 2 --consistent_wrist --edge_yaw 55 --out $A/isaac_demos_cw_edge > $A/isaac_demos_cw_edge.log 2>&1
grep -a "^RESULT" $A/isaac_demos_cw_edge.log || { echo FAILED; exit 1; }
rm -rf $A/isaac_demos_cw100; mkdir -p $A/isaac_demos_cw100
for i in $(seq 0 49); do n=$(printf %03d $i); m=$(printf %03d $((i+50)))
  ln -s $A/isaac_demos_cw/ep$n.npz $A/isaac_demos_cw100/ep$n.npz; ln -s $A/isaac_demos_cw_edge/ep$n.npz $A/isaac_demos_cw100/ep$m.npz; done
cp $A/isaac_demos_cw/meta.json $A/isaac_demos_cw100/meta.json
echo "$(date) converting"
$LEROBOT_PY -m manip_act.to_lerobot $A/isaac_demos_cw100 $A/lerobot/rind_isaac_cw100_front_wrist > $A/convert_cw100.log 2>&1 || { tail -5 $A/convert_cw100.log; echo FAILED; exit 1; }
grep "^kept" $A/convert_cw100.log
echo "$(date) training"
cd /root/act && CUDA_VISIBLE_DEVICES=1 .venv/bin/lerobot-train --dataset.repo_id=local/rind_isaac_cw100_front_wrist \
  --dataset.root=$A/lerobot/rind_isaac_cw100_front_wrist --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --batch_size=8 --steps=60000 --save_freq=20000 --log_freq=500 \
  --num_workers=4 --trackio.enable=false --output_dir=$A/train/act_rind_cw100 --job_name=act_rind_cw100 > $A/train_cw100.log 2>&1 || { tail -5 $A/train_cw100.log; echo FAILED; exit 1; }
echo "$(date) evaluating"
cd ${REPO:-/root/work/manip-learning}
CUDA_VISIBLE_DEVICES=0 $ISAAC_PY -m manip_act.isaac_eval_policy --headless --enable_cameras --controller policy \
  --checkpoint $A/train/act_rind_cw100/checkpoints/last/pretrained_model --lerobot_py $LEROBOT_PY \
  --episodes 50 --videos 3 --max_s 15 --seed 100 --out $A/eval/act_cw100 > $A/eval/act_cw100.log 2>&1
grep -a "^RESULT" $A/eval/act_cw100.log
echo "$(date) EDGE_DONE"
