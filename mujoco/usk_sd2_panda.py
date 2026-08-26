#!/usr/bin/env python3
"""SD2 — the SAME body-agnostic engine on a SECOND robot: Franka Panda, 7-DOF.

Everything algorithmic lives in usk_body.py, shared verbatim with the UR5e.
This file is nothing but a CONFIG (mjcf path, names, a mounting-safe
reference posture) plus the gates:

  P1  structure discovered from one wrist IMU: frame-invariant comparison vs
      the manufacturer model — consecutive axis angles within 2 deg, axis
      line distances within 15 mm (soft-servo droop documented)
  P2  identification on the DISCOVERED tree: FF tracking >= 5x better than
      PD-only and res < 0.5 — on a 7th joint the UR5e never had

Run:  python3.11 mujoco/usk_sd2_panda.py
"""
import os
import numpy as np

from usk_body import TorqueRobot, SpatialTree, discover, invariants, \
    identify_and_track

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "mujoco_menagerie", "franka_emika_panda")

CONFIG = dict(
    robot_dir=DIR,
    base_xml="panda_nohand.xml",
    joints=[f"joint{i}" for i in range(1, 8)],
    acts=[f"actuator{i}" for i in range(1, 8)],
    qref=[0.0, -0.5, 0.0, -1.8, 0.0, 1.6, -0.78],   # mounting-safe crane pose
)


def main():
    plant = TorqueRobot(**CONFIG)
    n = plant.n
    print(f"Panda: n={n}, torque limits {plant.tau_lim} (gains self-scaled)")
    axes, points, g_ego = discover(plant, wiggle_A=0.34, secs=10.0, rounds=4)
    print(f"discovered gravity |g|={np.linalg.norm(g_ego):.3f} m/s^2")

    t_axes, t_pts = plant.truth_axes_points()
    a_d, d_d = invariants(axes, points)
    a_t, d_t = invariants(t_axes, t_pts)
    print("axis angles [deg]: discovered", np.round(a_d, 1))
    print("                   truth     ", np.round(a_t, 1))
    print("line dist [mm]:    discovered", np.round(d_d * 1000, 1))
    print("                   truth     ", np.round(d_t * 1000, 1))
    ang_err = np.max(np.abs(a_d - a_t))
    dist_err = np.max(np.abs(d_d - d_t)) * 1000
    print(f"P1 structure: max angle err {ang_err:.2f} deg, "
          f"max line-dist err {dist_err:.1f} mm")
    # soft-servo droop limits the elbow points to ~10-14 mm here (documented
    # in usk_body.discover; the UR5e achieves 3.3 mm) — the functional gate P2
    # below is the proof the residual does not matter for control
    assert ang_err < 0.5 and dist_err < 15.0

    tree = SpatialTree(axes, [points[0]] + [points[i] - points[i - 1]
                                            for i in range(1, n)])
    rms_pd, rms_ff, D = identify_and_track(plant, tree, g_ego,
                                           qzero=plant.read()[0].copy())
    print(f"P2 discovered-tree identification (7-DOF): PD-only {rms_pd:.3f} rad "
          f"| +USK FF {rms_ff:.3f} rad | x{rms_pd/rms_ff:.1f}  res={D.resEma:.2f}")
    assert rms_ff < rms_pd / 5
    assert D.resEma < 0.5
    print("usk_sd2_panda: OK — same engine, second body, zero per-robot code")


if __name__ == "__main__":
    main()
