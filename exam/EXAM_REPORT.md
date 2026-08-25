# USK Capability Exam — 2026-08-25 15:34 (commit 51db2ff)

**Overall: PASS**

| Layer | Result | |
|---|---|---|
| C++ falsification gates (16 suites) | 16/16 | ✅ |
| Multi-seed statistics (N=50, 6 experiments) | pass | ✅ |
| MuJoCo foreign-engine bridge (M1-M4) | pass | ✅ |
| MuJoCo real-contact gripper (G1-G3) | pass | ✅ |
| Real UR5e, MuJoCo Menagerie (R1-R3) | pass | ✅ |

### N=50 statistics
```
A1  one babble -> global validity (random gains/friction/gravity):
  workspace sweep valid [%]          mean  95.9600  sd  2.1425  min  92.0000  max 100.0000  (n=50)
  covariance resets in 20 s work     mean   0.0000  sd  0.0000  min   0.0000  max   0.0000  (n=50)
A2  payload functional mass estimate (m ~ U[0.5,3.0] kg):
  relative mass error [%]            mean   2.9603  sd  0.4513  min   2.1787  max   4.0589  (n=50)
  within 25% of truth                50/50 = 100.0%
A3  in-envelope plant change (gain/fric/gravity/tilt), hands-off:
  recovery time to res<0.45 [s]      mean   5.6164  sd  3.1401  min   1.0000  max  16.7280  (n=50)
  deliveries in next 60 s            mean  16.2400  sd  2.6385  min  10.0000  max  20.0000  (n=50)
  false halts                        0/50 = 0.0%
A4  out-of-envelope collapse (gain 0.03):
  halted (no unsafe operation)       50/50 = 100.0%
  halt names the envelope            50/50 = 100.0%
  time to halt [s]                   mean   7.5788  sd  0.5722  min   6.5340  max   8.2600  (n=50)
B1  ONE demo -> execution in a randomly relocated scene:
  task success (err<8 cm, no halt)   50/50 = 100.0%
  placement error on success [mm]    mean  12.8856  sd 11.4398  min   1.0534  max  41.3350  (n=50)
C   model-class ablation (same plant, same single babble):
  (a) per-joint local: valid [%]     mean   0.7800  sd  0.6158  min   0.0000  max   3.0000  (n=50)
  (b) qdd-space MIMO: valid [%]      mean   0.3200  sd  0.4375  min   0.0000  max   1.5000  (n=50)
  (c) torque-space global: valid [%] mean  96.7500  sd  1.7121  min  91.5000  max 100.0000  (n=50)
  (a) sign flips / 60 local fits     mean  18.5600  sd  1.0333  min  16.0000  max  20.0000  (n=50)
paper_stats: done (paper/stats/results.csv)

```

### MuJoCo foreign-engine bridge (M1-M4)
```
M1 tracking RMS: PD-only 1.519 rad | +USK feedforward 0.238 rad | improvement x6.4  res=0.10
M2 payload: functional mass estimate 1.94 kg (true 2.00), res=0.19
M3 gain 0.75: recovered tracking RMS 0.007 rad, res=0.16, soft resets so far 4
M4 collapse 0.05: identified relative gain rho=0.012 -> HALT: outside the declared gain envelope
usk_mujoco_bridge: OK — USK identified and controlled MuJoCo's plant

```

### MuJoCo real-contact gripper (G1-G3)
```
G1 babble through noisy encoders: res=0.44
  reach errors: above 3 mm, grasp 66 mm
G2 pick-and-place: touch_felt=True lifted_z=0.300 holding_by_touch=True m_est=0.48 kg (true 0.40) box_final=(0.266,0.028)
  reach errors: above 2 mm, grasp 23 mm
G3 weak squeeze: touch_felt=True lifted_z=0.028 holding_by_touch=False m_est=0.64 kg (true 0.40) box_final=(0.545,0.028)
G3: the box slipped through the fingers (real force closure)
usk_mujoco_gripper: OK — real contact grasping through real sensors

```

### Real UR5e, MuJoCo Menagerie (R1-R3)
```
self-calibrated planar map: L=[0.425 0.392 0.1  ] sign=[1. 1. 1.] off=[ 3.14 -6.28  1.57]
R1 UR5e tracking RMS: PD-only 0.730 rad | +USK FF 0.319 rad | x2.3  res=3.17
R1 ablation: P13 (no armature/Coulomb cols) FF RMS 0.312 rad res=2.67 | P15 0.319 rad res=3.17
R2 tool mass: functional estimate 1.53 kg (true 1.50), res=9.72
R3 collapse 0.05: cmd~129 Nm, motion 0.01 rad/s, innov 40.4 -> HALT: actuator effectiveness below the declared envelope
usk_ur5e: OK — USK identified and controlled a real UR5e model

```
