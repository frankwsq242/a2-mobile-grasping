#!/bin/bash
# Written for our training server (paths under /root/work and /root/act); adjust them to your setup.
# consistent-wrist demos: Isaac env -> record 50 (noisy, 30% recovery, --consistent_wrist) -> LeRobot dataset
# -> ACT 60K (same hyper-parameters as v2) -> closed-loop eval on the same 50 poses as v2 (seed 100, 15 s)
source /root/work/atec_env.sh
set -x
cd /root/work
while ! grep -q COPY_DONE copy_env.log; do sleep 20; done
export UV_LINK_MODE=copy
[ -d IsaacLab ] || git clone -q --depth 1 -b v2.3.2 https://github.com/isaac-sim/IsaacLab.git
uv pip install -q -p $ISAAC_PY "setuptools<81" wheel
uv pip install -q -p $ISAAC_PY --no-build-isolation flatdict==4.0.1
uv pip install -q -p $ISAAC_PY -e IsaacLab/source/isaaclab -e IsaacLab/source/isaaclab_assets --extra-index-url https://pypi.nvidia.com
uv pip install -q -p $ISAAC_PY "mujoco==3.11.0" onnxruntime h5py imageio-ffmpeg trimesh scipy
$ISAAC_PY -c "import torch, isaaclab, mujoco, onnxruntime; print(\"isaac env ok\", torch.__version__, torch.cuda.is_available())"
while ! grep -q LEROBOT_DONE setup_lerobot.log; do sleep 20; done
set +x
echo "$(date) ENV_READY"
A=$ATEC_DATA/act; mkdir -p $A/eval $A/train
cd ${REPO:-/root/work/manip-learning}
echo "$(date) recording"
CUDA_VISIBLE_DEVICES=0 $ISAAC_PY -m manip_act.isaac_record --headless --enable_cameras --episodes 50 --videos 3 --recovery 0.3 \
  --seed 1 --consistent_wrist --out $A/isaac_demos_cw > $A/isaac_demos_cw.log 2>&1
grep -a "^RESULT" $A/isaac_demos_cw.log
echo "$(date) converting"
$LEROBOT_PY -m manip_act.to_lerobot $A/isaac_demos_cw $A/lerobot/rind_isaac_cw_front_wrist > $A/convert_cw.log 2>&1
grep "^kept" $A/convert_cw.log
echo "$(date) training"
cd /root/act && CUDA_VISIBLE_DEVICES=1 .venv/bin/lerobot-train --dataset.repo_id=local/rind_isaac_cw_front_wrist \
  --dataset.root=$A/lerobot/rind_isaac_cw_front_wrist --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --batch_size=8 --steps=60000 --save_freq=20000 --log_freq=500 \
  --num_workers=4 --trackio.enable=false --output_dir=$A/train/act_rind_cw --job_name=act_rind_cw > $A/train_cw.log 2>&1
grep -aE "step:60K|End of training" $A/train_cw.log | tail -2
echo "$(date) evaluating"
cd ${REPO:-/root/work/manip-learning}
CUDA_VISIBLE_DEVICES=0 $ISAAC_PY -m manip_act.isaac_eval_policy --headless --enable_cameras --controller policy \
  --checkpoint $A/train/act_rind_cw/checkpoints/last/pretrained_model --lerobot_py $LEROBOT_PY \
  --episodes 50 --videos 3 --max_s 15 --seed 100 --out $A/eval/act_cw > $A/eval/act_cw.log 2>&1
grep -a "^RESULT" $A/eval/act_cw.log
echo "$(date) PIPELINE_DONE"
