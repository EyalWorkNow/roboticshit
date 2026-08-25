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
