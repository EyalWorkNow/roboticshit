# USK vs MuJoCo — external-validity bridge

The plant is MuJoCo's own engine (inertia model, implicit integrator —
none of it ours); the controller/identifier is a faithful Python port of
`include/usk/arm3d.h` (torque-space Slotine–Li RLS with selective resets).
Nothing is fitted to the engine.

```sh
python3.11 -m pip install mujoco numpy
python3.11 mujoco/usk_mujoco_bridge.py
```

Results (deterministic):

| Experiment | Result |
|---|---|
| M1 one babble → feedforward tracking | PD-only 1.519 rad → +USK FF **0.238 rad (×6.4)** |
| M2 2.0 kg attached at runtime, never announced | functional mass estimate **1.94 kg** |
| M3 actuator gain cut to 0.75 (in-envelope) | recovered tracking RMS **0.007 rad**, no halt |
| M4 collapse to 0.05 | identified relative gain ρ=0.012 → **named envelope halt** |

Isaac Sim note: Isaac requires an NVIDIA RTX GPU (macOS unsupported). This
bridge is engine-agnostic by design — the same `GlobalDyn` port drives any
torque-controlled 3R chain; an Isaac/PhysX version needs only the ~30-line
`Plant` adapter rewritten against Isaac's articulation API.

## Real-gripper experiment (`usk_mujoco_gripper.py`)

A two-finger parallel gripper with REAL contact grasping and REAL sensors —
the controller reads nothing but: noisy encoders (jointpos/jointvel), two
touch sensors on the finger pads, and a wrist accelerometer. Engine truth is
used by the test harness only.

| | Result |
|---|---|
| G2 pick-and-place | pads touch (sensor), box **really lifted** 0.028→0.300 m by friction alone, carried, placed 34 mm from target |
| G2 weighing | 0.48 kg estimated from torque residuals (true 0.40) — the box mass is never announced |
| G3 weak squeeze | μN < mg ⇒ the box **really slips through the fingers**; the controller sees it lose touch on its own sensors |

Machinery that had to be earned (each from a failing run): closed-form
palm-vertical IK (resolved-rate limit-cycled), base height re-placed for
reach margin (2R subchain was 8 mm from singular), settle-then-close,
weigh only after a hop off the floor (else you weigh the floor), and a
θ-delta functional mass readout at a probe posture (a single static posture
is degenerate; raw noisy-encoder qdd differencing poisons RLS gravity
columns — real systems filter, or read the load off the servo integral).

## Real UR5e (`usk_ur5e.py`)

Runs USK on the manufacturer-calibrated UR5e from the MuJoCo Menagerie
(not vendored here — Apache-2.0; fetch once):

```sh
cd mujoco
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set universal_robots_ur5e
```

Results: FF tracking ×2.3 vs PD-only on the real model; runtime 1.5 kg tool
estimated 1.53 kg; collapse caught by the dead-actuator rule (named halt).
Negative results documented in the file header.

## Comprehensive exam

`python3 exam/run_exam.py` runs all five validation layers and writes
`exam/EXAM_REPORT.md`.

## Strawberry field mission (`usk_strawberry.py`)

A differential-drive cart (real rolling contact) + the validated arm and
scoop-lip gripper, harvesting fruit of varying size/mass/shape scattered on
the ground along a course. Sensors only: noisy encoders, fingertip touch,
finger-travel encoders, chassis IMU (gates identification while driving),
RTK-GNSS (σ 1 cm), and a σ-1 cm fruit detector. Engine truth is test-side.

Demonstrated, engine-verified: drive at 2.6 m/s → in-place align →
tactile ground-referenced descent → size-aware cage grasp → lift → carry →
wide rear bin. An 8 kg stone is grasped and REALLY slips through the
fingers on lift (78 N weight vs ~50 N friction ceiling) — the honest
failure the sensors themselves report.

Open frontier (documented in-file): per-berry reliability ~30-40% —
mm-level lateral centering under the 1 cm detector noise is the binding
constraint. Earned rules along the way: watermelon-seed squirt (close to
detected size, not to full travel), tactile ground referencing (touch the
floor, then +6 mm), lips must approach from above, condim≥4 or spheres
never stop rolling, and the collection bin must match placement scatter.
