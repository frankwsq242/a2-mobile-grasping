# a2-mobile-grasping

Learning-based grasping for a legged mobile manipulator: an AIRBOT Play arm with a G2 gripper on the back of a
Unitree A2 quadruped. The pipeline goes scripted expert demos -> LeRobot dataset -> ACT / flow-matching policy ->
closed-loop evaluation in an Isaac Lab digital twin of the robot. The twin includes the deployed leg policy,
sensor latency and noise, and compute-time accounting.

This was built for the ATEC 2026 real-world final, an outdoor autonomous mobile-manipulation challenge. The
competition course and the venue data are not part of this repository: the grasp scene here is a flat or
randomised ground with one item in front of the robot.

```mermaid
flowchart LR
    subgraph LOCO["Locomotion"]
        T1["PPO teacher<br/>with height scan"] --> T2["blind student<br/>DAgger"] --> T3["PPO fine-tune<br/>ft2 ONNX"]
    end
    subgraph TEST["Sim to robot computer"]
        V1["SIL<br/>MuJoCo + deploy loop"] --> V2["HIL<br/>Jetson Orin"] --> V3["HIL over<br/>Unitree DDS"]
    end
    subgraph GRASP["Grasping"]
        G1["scripted expert<br/>demos"] --> G2["LeRobot<br/>dataset"] --> G3["ACT /<br/>flow matching"] --> G4["closed-loop eval<br/>in the Isaac twin"]
    end
    T3 --> V1
    T3 -. "legs under the arm" .-> G4
    V3 --> R(["Unitree A2 + AIRBOT"])
    G4 --> R
```

**Engineering write-up:** [docs/hil_sil.md](docs/hil_sil.md) covers the SIL / HIL test ladder, latency
injection, the seeded hard-terrain sweep that found the blind student's stair weakness, and the Unitree DDS
fast path, with flowcharts and the measured results.

| | |
|---|---|
| ![Tracking error vs round trip](docs/figures/latency.svg) | ![Seeded Isaac sweep](docs/figures/sweep.svg) |
| ![One SIL run](docs/figures/sil_track.svg) | ![DDS cost on the Orin](docs/figures/dds.svg) |

## Layout

| Path | What |
|---|---|
| `manip_act/` | MuJoCo scene, IK, scripted expert, demo recorders (MuJoCo / Isaac), LeRobot converter, policy server, Isaac eval, modular grasp baselines, domain randomisation, policy latency benchmark (Jetson) |
| `a2_twin/` | A2 Pro robot numbers, the robot interface, ONNX leg-policy runner, sensor realism model, timing, Isaac articulation + sensors, and the Isaac twin |
| `assets/robots/` | A2 and AIRBOT Play + G2 URDFs and meshes (third-party, see `ATTRIBUTION.md`) |
| `assets/meshes/`, `assets/usd/` | graspable items: cups, paper bags, food container, watermelon rind (CC BY, see `ATTRIBUTION.md`) |
| `results/a2_policy/policy_a2_ft2.onnx` | A2 leg policy (velocity command + proprioception -> 12 joint targets) used by the twin |
| `a2_twin/hil/` | HIL wire format, UDP / Unitree DDS transport, raw-CDR encoder and decoder with a fast CRC |
| `scripts/hil_sim.py`, `scripts/hil_robot.py` | real-time MuJoCo A2 (PC side) and the deploy loop (robot-computer side); run both on one PC for SIL |
| `training/` | leg-policy training in mjlab: SuperMimic port, PPO teacher, DAgger student, PPO fine-tune, evaluation |
| `tests/` | robot interface, sensor model, CDR byte-compatibility with the Unitree SDK |
| `scripts/*.sh` | the server pipelines used for the grasp results below: record -> convert -> train -> eval |
| `docs/` | the SIL / HIL write-up and its figures (`docs/figures/make_figures.py`) |

## Pipeline (run from the repo root)

```bash
$ISAAC_PY -m manip_act.isaac_record --headless --enable_cameras --episodes 50 --consistent_wrist --out $DATA/demos
$LEROBOT_PY -m manip_act.to_lerobot $DATA/demos $DATA/lerobot/rind            # --same_size for multi_task_dit
lerobot-train --dataset.root=$DATA/lerobot/rind --policy.type=act ...           # see scripts/
$ISAAC_PY -m manip_act.isaac_eval_policy --headless --enable_cameras --controller policy \
  --checkpoint .../pretrained_model --lerobot_py $LEROBOT_PY --episodes 50 --seed 100 --max_s 15 --out $DATA/eval/x
```

Environments: Isaac Sim 5.1 + Isaac Lab 2.3.2 (+ mujoco 3.11, onnxruntime); LeRobot 0.7 in its own Python 3.12 venv.
`--clutter` turns on domain randomisation (lighting, ground colour and optional photo textures from
`$ATEC_TEXTURES`, distractor items, debris).

## Results: watermelon rind, 50 poses (eval seed 100, 15 s)

| Policy | Demos | Success |
|---|---|---|
| Modular (perception + IK) | - | 49 / 50 |
| ACT v2 | 50, IK posture flips between demos | 33 / 50 |
| ACT | 50, consistent wrist (`--consistent_wrist`) | 40 / 50 |
| ACT | 100, + 50 at yaw 55-90 deg (`--edge_yaw 55`) | 45 / 50 |
| Flow matching (multi_task_dit, horizon 64, 10 Euler steps, 30K steps) | same 100 | 41 / 50 |

Lesson: every gain came from the data, not the model. The expert must give one action per observation; the
remaining failures sit near yaw +-85 deg, where joint 6 (+-3.01 rad) cannot follow a half-symmetric item and the
expert's wrist must jump half a turn, and in grasps that slip on the lift.

## License

MIT for the code and the leg policy (`training/` also keeps the MIT notice of go2-supermimic and the Apache-2.0 notice of Unitree's A2 MJCF). Robot descriptions and item meshes keep their own licenses: see
[`ATTRIBUTION.md`](ATTRIBUTION.md).
