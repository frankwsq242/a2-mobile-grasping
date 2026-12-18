# A2 locomotion with SuperMimic

`a2_supermimic/` trains a velocity-tracking walking policy for the Unitree A2 Pro with **SuperMimic**
(a learned differentiable world model + back-propagation through imagined rollouts, arXiv:2610.28480).
No official SuperMimic code is released; this is ported from the community re-implementation
[go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic) (MIT, Go2 chase/dodge on mjlab) to:

- the **A2** (MJCF from Unitree's `unitree_rl_mjlab`, Apache-2.0; meshes = the vendored `unitree_ros` ones),
- **velocity tracking** on the terrain the Stage-1 trail needs (stairs up to 17 cm with 32 cm treads,
  slopes up to ~19 deg, cobble-like rough ground, box grids), with a 5-row curriculum,
- **Unitree's deploy interface**: the actor sees exactly the 47 `deploy.yaml` observations (angular
  velocity, gravity, command, gait phase, joint pos/vel, last action; history 1; blind, no linear velocity)
  and outputs 12 joint offsets x 0.25 at 50 Hz, so an exported policy runs on Unitree's deploy code.

What is kept from go2-supermimic: world model (`world_model.py`), replay buffer + rare-event archive
(`buffer.py`), the collect / fit-world-model / improve-policy loop with collapse guard and actor ramp
(`train.py`), soft survival and TD(lambda) critic (`imagine.py`). What is new: the A2 robot, the velocity
task and rewards (`rewards.py`, written once for the env and for imagination), terrain (`terrain.py`), the
deploy-layout observation (`state.py`), ONNX export.

## Run (on the GPU box)

Separate venv (do not touch the Isaac one): `uv venv /root/sm_venv --python 3.11` and
`uv pip install "mjlab>=1.6"` (mjlab 1.6.0, MuJoCo Warp 3.11, torch 2.15 cu132 on the RTX 5090).

```bash
cd final_env/training
PYTHONPATH=. /root/sm_venv/bin/python -m a2_supermimic.train --terrain true --num-envs 2048 \
    --buffer-len 800 --iterations 30000 --imag-batch 8192 --run-name a2_terrain
# smoke test: --terrain false --num-envs 64 --buffer-len 64 --iterations 40 --compile false
```

4096 envs do not fit on the 32 GB card with terrain contacts; 2048 envs use ~27 GB and run ~8 it/s
(30k iterations ~ 1 h). Every `TrainCfg` field is a flag. Checkpoints: `logs/a2_supermimic/<run>/model_<it>.pt`.

Export for the robot (`deploy/robots/a2/config/policy/velocity/<version>/exported/policy.onnx` in
Unitree's deploy tree, with the same `params/deploy.yaml` as Unitree's v0):

```bash
PYTHONPATH=. /root/sm_venv/bin/python -c "from a2_supermimic.train import export_onnx; export_onnx('model.pt', 'policy.onnx')"
```

Sim-to-sim in the competition environment (Isaac Sim): `scripts/isaac_eval_a2_policy.py` walks the policy
along Section A of the 1 km ring with the real judge.

## First result (run `a2_terrain_v1`, 30k iterations, 63 min on one RTX 5090)

Policy committed as `results/a2_policy/policy.onnx` (47 -> 12, self-contained, matches PyTorch to 1e-5).

| Test | Result |
|---|---|
| mjlab, flat, command 0.4 / 0.8 / 1.5 m/s | 0.36 / 0.75 / 1.47 m/s, no falls |
| mjlab, terrain at 0.8 m/s (rows 1 -> 5) | flat 0.75-0.70, rough 0.74-0.77; stairs: see the correction below |
| Isaac (sim-to-sim), Section B asphalt at 0.8 m/s | 0.79 m/s, 31 m in 39 s, no falls |
| Isaac, Section A at 0.8 m/s | 0.78-0.81 m/s over start, meadow, 9.7 deg climb and earth trail (66 m, cp1-cp3, no falls); **stops at the first 15 cm stair riser** |

Diagnosis (`scripts/isaac_eval_a2_policy.py --diag_contacts`): only the feet touch the ground (the URDF and
MJCF feet are the same 3.2 cm spheres); at the riser the front feet swing only ~5-6 cm high and press into the
vertical face (100-150 N backward, some contacts with zero vertical force). The blind policy does not know a
step is coming. Details: `results/a2_policy/`.

## v2: height scan + stair-aware rewards (run `a2_scan_v2`, warm-started from v1)

- **Actor input 47 -> 124**: the 47 deploy values plus a 77-point local height scan (11 x 7 grid, 1.5 x 0.72 m,
  base height above the ground at each point), i.e. the robot-centric elevation map a LiDAR stack gives on the
  robot. Sensor model (ASSUMED): +-3 cm per-cell noise, +-3 cm per-episode offset, 5 % dropped cells (read as
  flat). In imagination the scan comes from the height field and is differentiable in the pose.
- **Rewards** (ideas from the team's Task-A B2 work in `source/atec_rl_lab/.../velocity/mdp`): swing clearance
  only penalises a *deficit* against 10 cm + the rise 25 cm ahead of the foot (lift high for a riser, never
  punished for lifting higher); `forward_stall` (forward command but < 0.12 m/s); `foot_stumble` (foot centre
  over a higher surface than itself, i.e. toe into a riser).
- Terrain: more stairs (25 % up, 20 % down), 5-18 cm risers.
- Warm start: new actor inputs start at zero weight (`expand_actor_inputs`), world model and critic carry over.
- Deploying it needs a height-scan observation in Unitree's deploy code, fed by a LiDAR elevation map.

**Result and a correction.** `evaluate.py` first mislabelled the pyramid-stair columns (on `pyramid_stairs` the
robot starts on the raised centre and walks *down*; on `pyramid_stairs_inv` it walks *up*). Measured by height
gained, v2 in mjlab at 0.6 m/s climbs 5 / 8 cm steps (+0.47 / +0.78 m in 12 s), half-climbs 11 cm steps, and
**stalls in front of 15 / 18 cm steps** (0.01 m/s, no height gained, feet lifted at most 13 cm). It descends
18 cm steps. In Isaac it stalls the same way at the 15 cm stairs of Sections A and C (scan sees the steps
correctly; the feet are not blocked, it steps in place). Lifting the joint velocity caps or raising the foot
friction in Isaac changes nothing. So this is not a sim-to-sim gap: the policy has not learned high steps.
Likely cause, as the go2-supermimic author notes for hard terrain: the world model rarely sees successful
high-step climbs, so imagination gives no useful gradient there.

## Caveats

- Community port of an unofficial re-implementation: check results in sim (and sim-to-sim) before the robot.
- go2-supermimic needed a separate terrain-walking policy to collect world-model data on hard terrain; this
  port trains on terrain from scratch with a curriculum instead. If hard rows stall, add a data driver.
- No random pushes during training (a deterministic world model cannot represent them, SuperMimic App. A).
