# USK Capability Exam — 2026-08-27 14:25 (commit c823896)

**Overall: PASS**

| Layer | Result | |
|---|---|---|
| C++ falsification gates (23 suites) | 23/23 | ✅ |
| Multi-seed statistics (N=50, 6 experiments) | pass | ✅ |
| MuJoCo foreign-engine bridge (M1-M4) | pass | ✅ |
| MuJoCo real-contact gripper (G1-G3) | pass | ✅ |
| Real UR5e planar subspace (R1-R3) | pass | ✅ |
| FULL 6-DOF UR5e, GENERATED regressor (U1-U2) | pass | ✅ |
| STRUCTURE DISCOVERY from one IMU (D1-D2) | pass | ✅ |
| SD2 body-agnostic engine: UR5e config | pass | ✅ |
| SD2 body-agnostic engine: Panda 7-DOF (P1-P2) | pass | ✅ |
| SD3 sabotage: bend localized + seize survived | pass | ✅ |
| WP4 corpus transfer: ur5e claim compounds on panda | pass | ✅ |
| WP2 seed-panel distribution gates (N=30) | pass | ✅ |
| WP7 dossier: generated + externally validated | pass | ✅ |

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

### Real UR5e planar subspace (R1-R3)
```
self-calibrated planar map: L=[0.425 0.392 0.1  ] sign=[1. 1. 1.] off=[ 3.14 -6.28  1.57]
R1 UR5e tracking RMS: PD-only 0.730 rad | +USK FF 0.319 rad | x2.3  res=3.17
R1 ablation: P13 (no armature/Coulomb cols) FF RMS 0.312 rad res=2.67 | P15 0.319 rad res=3.17
R2 tool mass: functional estimate 1.53 kg (true 1.50), res=9.72
R3 collapse 0.05: cmd~129 Nm, motion 0.01 rad/s, innov 40.4 -> HALT: actuator effectiveness below the declared envelope
usk_ur5e: OK — USK identified and controlled a real UR5e model

```

### FULL 6-DOF UR5e, GENERATED regressor (U1-U2)
```
self-measured tree (q=0 probe):
  joint 0: axis [0. 0. 1.] off [0.    0.    0.163]
  joint 1: axis [ 0. -1.  0.] off [ 0.    -0.138  0.   ]
  joint 2: axis [ 0. -1.  0.] off [-0.425  0.131  0.   ]
  joint 3: axis [ 0. -1.  0.] off [-0.392  0.     0.   ]
  joint 4: axis [-0.  0. -1.] off [ 0.    -0.127  0.   ]
  joint 5: axis [ 0. -1.  0.] off [ 0.   0.  -0.1]
U1 FULL 6-DOF UR5e, generated regressor: PD-only 0.973 rad | +USK FF 0.043 rad | x22.7  res=0.10
U2 tool mass: functional estimate 1.51 kg (true 1.50), res=0.31
usk_spatial_ur5e: OK — six joints, zero hand-written structure

```

### STRUCTURE DISCOVERY from one IMU (D1-D2)
```
discovered gravity in the ego frame: |g|=9.810 m/s^2
consecutive axis angles [deg]:  discovered [88.9  0.2  0.1 90.  90. ] 
                                truth      [90.  0.  0. 90. 90.]
axis line distances [mm]:       discovered [6.000e-01 4.270e+02 3.953e+02 1.000e-01 0.000e+00] 
                                truth      [  0. 425. 392.   0.   0.]
D1 structure: max angle err 1.10 deg, max line-dist err 3.3 mm
D2 discovered-tree identification: PD-only 0.977 rad | +USK FF 0.043 rad | x22.5  res=0.16
usk_discover: OK — the robot derived its own body from one IMU and its encoders

```

### SD2 body-agnostic engine: UR5e config
```
UR5e via usk_body: |g|=9.810, angle err 0.01 deg, line-dist err 3.3 mm
UR5e via usk_body: PD 1.368 | FF 0.142 rad | x9.6 res=0.11
usk_sd2_ur5e: OK — identical engine as the Panda run

```

### SD2 body-agnostic engine: Panda 7-DOF (P1-P2)
```
Panda: n=7, torque limits [87. 87. 87. 87. 12. 12. 12.] (gains self-scaled)
discovered gravity |g|=9.810 m/s^2
axis angles [deg]: discovered [90. 90. 90. 90. 90. 90.]
                   truth      [90. 90. 90. 90. 90. 90.]
line dist [mm]:    discovered [ 0.3  3.3 76.9 96.3  0.1 88.9]
                   truth      [ 0.   0.  82.5 82.5  0.  88. ]
P1 structure: max angle err 0.01 deg, max line-dist err 13.8 mm
P2 discovered-tree identification (7-DOF): PD-only 1.005 rad | +USK FF 0.033 rad | x30.8  res=0.12
usk_sd2_panda: OK — same engine, second body, zero per-robot code

```

### SD3 sabotage: bend localized + seize survived
```
healthy: FF 0.142 rad (x9.6), res=0.11, gravity contract 0.02 deg
S-A bend: gravity-contract mismatch 4.9 deg -> STRUCTURE SUSPECT declared
  invariant diff [deg]: [0. 0. 5. 0. 0.]
  LOCALIZED: the joint 2-3 mount changed by 5.0 deg (injected: 5.0 deg bend of the wrist-1 mount = axis 3 tilted relative to axis 2)
  re-declared + re-identified: FF 0.163 rad (x8.4), res=0.11
S-B seize: joint 3 named SEIZED (commanded 0.25 rad wiggle, encoder answered 60.9 mrad) — rebuilding as a 5-joint machine
  5-joint recovery: FF 0.145 rad (x9.4), res=0.06
usk_sd3_sabotage: OK — damage discovered, localized, named, survived

```

### WP4 corpus transfer: ur5e claim compounds on panda
```
X-A ur5e: full protocol 61 sim-s, lite 37 sim-s; invariant deltas 0.00 deg / 4.2 mm
X-B panda: claim 1 arrived ON PROBATION, fiat graduation refused ('REFUSED (no local evidence or not on probation)')
X-B panda functional check on the lite tree: PD 1.005 | FF 0.033 rad | x30.8 res=0.09
X-B panda: LOCAL evidence graduated the transferred claim
X-C panda discovery-protocol cost: cold 84 sim-s -> with transferred prior 50 sim-s (saving 41%)
X-D chain: ur5e corpus hash ade6edc092bfac1c, panda chain_prev ade6edc092bfac1c
usk_transfer: OK — knowledge compounded across bodies, on probation

```

### WP2 panel gates
```
  ok binned>=1: bound 0.47 vs bar 0.35 (19/30)
  ok grasps>=5: bound 0.34 vs bar 0.25 (15/30)
  ok stone_honest: bound 0.90 vs bar 0.85 (30/30)
  ok v2_caught: bound 0.61 vs bar 0.45 (23/30)
  ok v2_recovered: bound 0.57 vs bar 0.40 (22/30)
panel gate OK — 5 distribution certificates hold (N=30, delta=0.05)

```

### WP7 dossier
```
dossier: 2 claims from 2 corpora -> exam/DOSSIER.json + DOSSIER.md
ok exam/corpus_ur5e.usk: hash ade6edc092bfac1c refolded independently, 1 claim statuses replay-verified
ok exam/corpus_panda.usk: hash 3ef1555c2e55acf6 refolded independently, 1 claim statuses replay-verified
ok exam/corpus_panda.usk: chain_prev ade6edc092bfac1c links to a listed corpus
dossier VALID — independent implementation agrees

```
