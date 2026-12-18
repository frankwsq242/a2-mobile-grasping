#!/bin/bash
# Written for our training server (paths under /root/work and /root/act); adjust them to your setup.
# flow matching (multi_task_dit) on the same 100-demo dataset as ACT cw100 (45/50); then the same 50-pose eval
source /root/work/atec_env.sh
A=$ATEC_DATA/act; STEPS=${STEPS:-30000}; OUT=${OUT:-$A/train/fm_rind_cw100}
cd /root/act && CUDA_VISIBLE_DEVICES=1 .venv/bin/lerobot-train --dataset.repo_id=local/rind_isaac_cw100_same \
  --dataset.root=$A/lerobot/rind_isaac_cw100_same --policy.type=multi_task_dit --policy.objective=flow_matching \
  --policy.horizon=64 --policy.n_action_steps=32 --policy.n_obs_steps=2 --policy.num_integration_steps=10 \
  --policy.image_resize_shape="[240,320]" --policy.optimizer_lr=5e-5 \
  --policy.device=cuda --policy.push_to_hub=false --batch_size=32 --steps=$STEPS --save_freq=10000 --log_freq=200 \
  --num_workers=8 --trackio.enable=false --output_dir=$OUT --job_name=fm_rind_cw100 || { echo FAILED; exit 1; }
[ "$STEPS" -lt 1000 ] && exit 0
echo "$(date) evaluating"
cd ${REPO:-/root/work/manip-learning}
CUDA_VISIBLE_DEVICES=0 $ISAAC_PY -m manip_act.isaac_eval_policy --headless --enable_cameras --controller policy \
  --checkpoint $OUT/checkpoints/last/pretrained_model --lerobot_py $LEROBOT_PY \
  --episodes 50 --videos 3 --max_s 15 --seed 100 --out $A/eval/fm_cw100 > $A/eval/fm_cw100.log 2>&1
grep -a "^RESULT" $A/eval/fm_cw100.log
echo "$(date) FM_DONE"
