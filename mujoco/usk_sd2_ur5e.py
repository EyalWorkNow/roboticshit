#!/usr/bin/env python3
"""SD2 counterpart: the SAME usk_body engine on the UR5e — proving that both
robots run the identical code path and differ by a config block only.

Run:  python3.11 mujoco/usk_sd2_ur5e.py
"""
import os
import numpy as np

from usk_body import TorqueRobot, SpatialTree, discover, invariants, \
    identify_and_track

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIG = dict(
    robot_dir=os.path.join(HERE, "mujoco_menagerie", "universal_robots_ur5e"),
    base_xml="ur5e.xml",
    joints=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
    acts=["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2",
          "wrist_3"],
    qref=[0.0, -1.0, -1.4, -0.7, 1.57, 0.5],        # mounting-safe crane pose
)


def main():
    plant = TorqueRobot(**CONFIG)
    axes, points, g_ego = discover(plant)
    t_axes, t_pts = plant.truth_axes_points()
    a_d, d_d = invariants(axes, points)
    a_t, d_t = invariants(t_axes, t_pts)
    ang_err = np.max(np.abs(a_d - a_t))
    dist_err = np.max(np.abs(d_d - d_t)) * 1000
    print(f"UR5e via usk_body: |g|={np.linalg.norm(g_ego):.3f}, "
          f"angle err {ang_err:.2f} deg, line-dist err {dist_err:.1f} mm")
    assert ang_err < 0.5 and dist_err < 6.0
    tree = SpatialTree(axes, [points[0]] + [points[i] - points[i - 1]
                                            for i in range(1, plant.n)])
    rms_pd, rms_ff, D = identify_and_track(plant, tree, g_ego,
                                           qzero=plant.read()[0].copy())
    print(f"UR5e via usk_body: PD {rms_pd:.3f} | FF {rms_ff:.3f} rad "
          f"| x{rms_pd/rms_ff:.1f} res={D.resEma:.2f}")
    assert rms_ff < rms_pd / 5 and D.resEma < 0.5
    print("usk_sd2_ur5e: OK — identical engine as the Panda run")


if __name__ == "__main__":
    main()
