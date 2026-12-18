# From simulation to the robot's computer: SIL and HIL for the A2 deploy loop

The leg policy is trained in MuJoCo (mjlab). Before it can drive a real Unitree A2, three things that training
never sees have to be tested: **timing** (the policy runs on a Jetson, behind a network and motor drivers),
**the deploy code itself** (observation layout, SDK motor order, PD gains, safety), and **a different physics
engine**. This page is how that was done, one layer at a time, and what each layer found.

## The test ladder

Each rung adds one source of reality and keeps the rest fixed, so a failure points at what was just added.

```mermaid
flowchart LR
    U["Unit tests<br/>kinematic robot,<br/>no physics"] --> S1["SIL, lockstep<br/>Isaac twin +<br/>compute accounting"]
    S1 --> S2["SIL, real time<br/>MuJoCo A2 + deploy loop<br/>on one PC, UDP"]
    S2 --> H1["HIL, flat ground<br/>MuJoCo on the PC,<br/>loop on the Jetson"]
    H1 --> H2["HIL, hard terrain<br/>Isaac CPU PhysX paced<br/>to real time + Jetson"]
    H2 --> H3["HIL over Unitree DDS<br/>rt/lowstate, rt/lowcmd,<br/>CRC, CDR"]
    H3 --> R(["Robot"])

    classDef sil fill:#e8f1fc,stroke:#257de0,color:#191919
    classDef hil fill:#fdeee5,stroke:#f47230,color:#191919
    class U,S1,S2 sil
    class H1,H2,H3 hil
```

| Rung | What it adds | What it catches | Code |
|---|---|---|---|
| Unit tests | the robot interface, odometry drift, delay lines | interface and bookkeeping bugs | `tests/`, `a2_twin/platform/kinematic.py` |
| SIL, lockstep | sensor latency / jitter / drops / noise, the stack's own compute time charged to sim time | a slow planner, a planner whose cost grows with the map | `a2_twin/isaac/twin.py`, `a2_twin/platform/{sensor_model,timing}.py` |
| SIL, real time | the deploy loop as a separate process, wall-clock deadlines, a real socket | races, stale data from backed-up queues, blocking calls | `scripts/hil_sim.py` + `scripts/hil_robot.py` on `127.0.0.1` |
| HIL, flat | the Jetson's CPU, the Ethernet link, injected delay | compute budget, latency sensitivity of the policy | same two scripts, two machines |
| HIL, hard terrain | another physics engine (PhysX), stairs, slopes, pebbles | sim-to-sim gaps that only show on stairs with delay | Isaac side not included (built on the competition course) |
| HIL over DDS | the transport the robot actually speaks | serialisation cost, CRC, GIL contention at 500 Hz | `a2_twin/hil/{transport,unitree_cdr}.py` |

## The loop under test

The robot side is exactly what will run on the A2, except the transport. The simulator plays the motors: it
applies the PD targets like the motor drivers do and sends Unitree-style low-level state.

```mermaid
flowchart LR
    subgraph PC["PC, CPU only (scripts/hil_sim.py)"]
        M["MuJoCo A2 + folded AIRBOT<br/>same MJCF, actuators and solver<br/>as training, paced to real time"]
        D["optional injected delay<br/>D + abs(N(0, J)) ms"]
    end
    subgraph J["Jetson AGX Orin (scripts/hil_robot.py)"]
        P["LegPolicyRunner<br/>ONNX on the CPU, 47 x 5 history"]
        S["safety: stale state, tilt,<br/>non-finite, target clip"]
    end
    M -- "LowState 200 Hz<br/>IMU, q, dq, tau, tick" --> P
    P --> S
    S -- "LowCmd 50 Hz<br/>q targets, kp, kd, tick echo" --> D
    D --> M
```

One control cycle, and how the round trip is measured (the command carries the tick of the state it was
computed from, so the simulator times state-out to command-applied on its own clock):

```mermaid
sequenceDiagram
    participant Sim as Simulator (PC)
    participant Jet as Deploy loop (Jetson)
    loop every 5 ms
        Sim->>Jet: LowState(tick n, IMU, motors)
    end
    Note over Jet: wake at the absolute 20 ms deadline<br/>take only the newest state
    Jet->>Jet: observation, ONNX policy (0.24 ms), PD targets
    Jet->>Sim: LowCmd(targets, kp, kd, echo tick n)
    Note over Sim: apply at the next physics step<br/>round trip = now - time of tick n
```

Safety is a small state machine, the same as on the robot:

```mermaid
stateDiagram-v2
    [*] --> Wait
    Wait --> Run: first LowState
    Run --> StaleDamping: no fresh state for state_timeout
    StaleDamping --> Run: fresh state again
    Run --> Latched: tilt over 60 deg
    Run --> Latched: non-finite targets
    Latched --> Latched: damping until restart
    note right of Run
        targets clipped to
        +-1 rad around the default pose
    end note
```

## What each rung found

### SIL on one PC (reproduce it in a minute)

```bash
PYTHONPATH=training python scripts/hil_sim.py --robot 127.0.0.1 --seconds 75 --out outputs/sil/sim &
python scripts/hil_robot.py --sim 127.0.0.1 --seconds 62 --out outputs/sil/robot
```

![One SIL run: commanded vs measured velocity](figures/sil_track.svg)

The run above (deployed policy ft2, A2 with the folded arm, 44.5 kg): 3100 cycles at 50.0 Hz, inference
0.24 / 0.28 ms p50 / p99, round trip 4.8 ms p50 (9.9 ms max), 0 stale cycles, 0 falls, 19.5 m walked, mean
tracking error 0.027 m/s forward and 0.041 rad/s in yaw. Logs: `docs/figures/sil_*.json`, `sil_track.npy`.

### HIL on flat ground: compute is cheap, latency is not

- **Compute is not the problem.** The policy takes 0.4 ms of the 20 ms period on one Orin core and the loop
  holds 50 Hz with microsecond wake jitter. With all 12 cores busy one wake came 10.5 ms late, so on the robot
  the loop runs with real-time priority on an isolated core.
- **The first policy (v4) was latency-sensitive.** Its tracking error tripled from a 15 ms round trip and it
  fell at 40 ms. The robot's own path (Jetson, DDS, motor drivers) was unmeasured, so the margin was too thin.
- **Fix in training, not in deployment:** v6 trains with a random 0-30 ms actuator delay. Tracking stays flat
  up to a 45 ms round trip.

![Tracking error vs round trip](figures/latency.svg)

- **HIL also caught a training bug.** v6 had a constant 0.09 rad/s yaw error even with no delay: its terrain
  curriculum counted a robot walking in circles as progress, so it learned to circle. v6b fixed the
  curriculum (`training/a2_supermimic/nav_command.py`); v6c added a narrow tracking term so slow commands
  (back off, side-step) are not rewarded for standing still.
- **Safety works.** In the run that fell, the Jetson latched damping at the tip-over; when the simulator stopped
  early, it sent damping for every stale cycle.

### HIL on hard terrain: the weak spot was stairs, in a different physics engine

Isaac Sim on CPU PhysX, paced to real time (about 1 ms per 5 ms physics step), drives the same Jetson loop over
procedurally built courses: slopes, 15 cm stairs up and down, pebbles. A route harness sends the velocity
command inside `LowState`. From a ~14 to a ~24 ms round trip about one run in five failed, always on stairs going
up, never on slopes, pebbles, stairs down or flat ground.

Single deterministic runs flipped between pass and fail with a 5 ms change in delay, so they could not rank
policies. The fix was a **seeded sweep**: every run randomises start pose, gait phase, arm pose, observation
noise and delay jitter; policy x course x delay, 10 runs per cell, 4 in parallel on CPU PhysX.

```mermaid
flowchart TD
    A["v6c blind student<br/>stairs up 81/100"] --> Q1{"teacher with the<br/>height scan?"}
    Q1 -- "20/20: the gait can climb" --> Q2{"longer history<br/>or leg friction?"}
    Q2 -- "v6e, 5 or 25 frames:<br/>41/50, no gain" --> F1["ft1: PPO fine-tune of the student<br/>critic from the teacher, DAgger term decays"]
    F1 -- "96/100, but action std<br/>collapses after 1500 it" --> F2["ft2: same, std floored at 0.2"]
    F2 --> OK(["100/100 on both courses, both seed sets<br/>HIL 18/18, deployed"])
```

![Seeded Isaac sweep](figures/sweep.svg)

The diagnosis mattered more than the fix: the teacher (which sees the ground) climbed 20 of 20, so the gait
could do PhysX stairs and the failures came from the blind student not knowing a riser was ahead. More
history did not help; fine-tuning the student with PPO against a privileged critic did, once the action
noise was kept from collapsing.

### HIL over Unitree DDS: the SDK's Python path was the cost

The A2 speaks CycloneDDS (`rt/lowstate`, `rt/lowcmd`, `unitree_go` messages with Unitree's CRC32).
`a2_twin/hil/transport.py` gives the loop one interface for UDP and DDS (`--transport udp|dds`). With the SDK as
shipped, sending one command cost ~1.6 ms on the Orin (the CRC packs every field in Python), and with a
listener per sample the robot's 500 Hz state stream held the GIL and pushed it to 2.4 ms.

```mermaid
flowchart LR
    subgraph SDK["unitree_sdk2_python as shipped"]
        A1["listener callback per sample<br/>(500 Hz, holds the GIL)"] --> A2["Python IDL decode"]
        A3["CRC packs every field<br/>in Python"] --> A4["IDL encode + write"]
    end
    subgraph RAW["fast path (a2_twin/hil/unitree_cdr.py)"]
        B1["take newest sample only,<br/>no listener"] --> B2["read raw CDR<br/>at fixed offsets"]
        B3["CRC over a numpy image<br/>of the packed struct"] --> B4["write raw CDR"]
    end
```

The fast path is byte-identical to cyclonedds' serializer and gives the same CRC as the SDK
(`tests/test_unitree_cdr.py`, run against the real SDK). The simulator side checks every command with the
SDK's own CRC: no failure in any run.

![DDS cost on the Orin](figures/dds.svg)

## Training side, briefly

`training/a2_supermimic/` trains the leg policy in mjlab on the A2 MJCF (Unitree's `unitree_rl_mjlab`) with the
deploy observation layout (47 values, blind, no linear velocity): a PPO teacher that sees a height scan, a blind
student distilled with DAgger, then PPO fine-tuning of the student (ft1 / ft2). It is ported from the MIT
go2-supermimic re-implementation of SuperMimic (world model + back-propagation through imagined rollouts), which
was the first recipe tried. See `training/README.md` and the `run_*.sh` recipes (written for our training
server, adjust the paths).

## Figures

`python docs/figures/make_figures.py` regenerates every chart from the numbers above and the SIL log.
