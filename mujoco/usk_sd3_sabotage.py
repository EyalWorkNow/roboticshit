#!/usr/bin/env python3
"""SD3 — SABOTAGE: structural damage is discovered, LOCALIZED, named, and
survived (MASTER_PLAN Bet 1, final gate).

Two injuries on the UR5e, both silent (the controller is never told):

  S-A  BENT LINK: the wrist-1 mount is bent 5 deg (collision damage). The
       persistent innovation is the tripwire; the robot re-runs its own
       structure probes, diffs the frame-invariant signature, LOCALIZES the
       bend to the correct joint pair, re-declares the tree, re-identifies,
       and recovers control quality.
  S-B  SEIZED JOINT: wrist_1 freezes (massive friction). The probe finds an
       actuator whose encoder no longer answers, names it, rebuilds the body
       as a 5-joint machine (the stuck link fuses into its parent — the
       ego-frame tree convention absorbs this natively), and keeps working.

Run:  python3.11 mujoco/usk_sd3_sabotage.py
"""
import os
import numpy as np
import mujoco

from usk_body import (TorqueRobot, SpatialTree, SpatialDyn, discover,
                      invariants, identify_and_track, DT)

HERE = os.path.dirname(os.path.abspath(__file__))

CONFIG = dict(
    robot_dir=os.path.join(HERE, "mujoco_menagerie", "universal_robots_ur5e"),
    base_xml="ur5e.xml",
    joints=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
    acts=["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2",
          "wrist_3"],
    qref=[0.0, -1.0, -1.4, -0.7, 1.57, 0.5],
)


class SubsetRobot:
    """view of a TorqueRobot with some joints declared inactive (seized)."""

    def __init__(self, base, active):
        self.base = base
        self.active = list(active)
        self.n = len(self.active)
        self.tau_lim = base.tau_lim[self.active]
        self.KP = base.KP[self.active]
        self.KD = base.KD[self.active]
        self.qref = base.qref[self.active]

    def read(self):
        q, qd = self.base.read()
        return q[self.active], qd[self.active]

    def imu(self):
        return self.base.imu()

    def step(self, tau):
        full = np.zeros(self.base.n)
        for k, j in enumerate(self.active):
            full[j] = tau[k]
        self.base.step(full)

    def pd_hold(self, target):
        q, qd = self.read()
        raw = self.KP * (target - q) - self.KD * qd
        return np.clip(raw, -self.tau_lim * 0.97, self.tau_lim * 0.97)

    def truth_axes_points(self):
        ax, pt = self.base.truth_axes_points()
        return [ax[j] for j in self.active], [pt[j] for j in self.active]


def work_and_watch(plant, tree, g_ego, qzero, D, secs=8.0, baseline=None):
    """run the tracking task and return the settled innovation level."""
    n = plant.n
    lim = plant.tau_lim * 0.97
    iw = np.zeros(n)
    wfr = 0.5 + 0.17 * np.arange(n)
    for i in range(int(secs / DT)):
        ts = i * DT
        q, qd = plant.read()
        q = q - qzero
        qref = 0.35 * np.sin(wfr * ts + np.arange(n))
        qdref = 0.35 * wfr * np.cos(wfr * ts + np.arange(n))
        qd_des = qdref + 3.0 * (qref - q)
        qdd_des = 8.0 * (qd_des - qd)
        tau = D.feedforward(q, qd, qdd_des)
        iw = np.clip(iw + 15.0 * (qd_des - qd) * DT, -40, 40)
        raw = tau + 6.0 * (qd_des - qd) + iw
        tau = np.clip(raw, -lim, lim)
        plant.step(tau)
        q2, qd2 = plant.read()
        D.observe(tau, q, qd, (qd2[0:n] - qd) / DT if False else (q2 - qzero - q) * 0 + (qd2 - qd) / DT,
                  sat=bool(np.any(np.abs(raw) > lim)))
    return D.resEma


def gravity_contract(plant, tree, g_ego, qzero, n_postures=5, hold=1.2):
    """the kinematic falsifier: at held postures, the tree predicts the
    accelerometer's gravity direction; a bent link breaks the agreement."""
    n = plant.n
    rng = np.random.default_rng(3)
    worst = 0.0
    for k in range(n_postures):
        tgt = plant.qref + rng.uniform(-0.35, 0.35, n)
        for _ in range(int(hold / DT)):
            plant.step(plant.pd_hold(tgt))
        f = np.zeros(3)
        for _ in range(int(0.4 / DT)):
            plant.step(plant.pd_hold(tgt))
            f += plant.imu()[1]
        f /= int(0.4 / DT)
        q = plant.read()[0] - qzero
        R, p, w, dw, a = tree.kin(q, np.zeros(n), np.zeros(n), np.zeros(3))
        g_pred_local = R[n - 1].T @ g_ego
        g_meas_local = -f
        c = np.clip(g_pred_local @ g_meas_local /
                    (np.linalg.norm(g_pred_local) * np.linalg.norm(g_meas_local)),
                    -1, 1)
        worst = max(worst, float(np.degrees(np.arccos(c))))
    return worst


def main():
    base = TorqueRobot(**CONFIG)
    m = base.model

    # ---- healthy baseline: discover, identify, work ----
    axes0, pts0, g0 = discover(base)
    a0, d0 = invariants(axes0, pts0)
    tree0 = SpatialTree(axes0, [pts0[0]] + [pts0[i] - pts0[i - 1]
                                            for i in range(1, base.n)])
    qz = base.read()[0].copy()
    rms_pd, rms_ff, D = identify_and_track(base, tree0, g0, qzero=qz)
    res_healthy = D.resEma
    mis0 = gravity_contract(base, tree0, g0, qz)
    print(f"healthy: FF {rms_ff:.3f} rad (x{rms_pd/rms_ff:.1f}), res={res_healthy:.2f}, "
          f"gravity contract {mis0:.2f} deg")
    assert mis0 < 1.5

    # =========== S-A: BEND the wrist-1 mount by 5 degrees, silently ===========
    w1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_1_link")
    quat0 = m.body_quat[w1].copy()
    bend = np.array([np.cos(np.radians(2.5)), np.sin(np.radians(2.5)), 0, 0])
    q_new = np.zeros(4)
    mujoco.mju_mulQuat(q_new, m.body_quat[w1], bend)
    m.body_quat[w1] = q_new
    mujoco.mj_setConst(m, base.data)

    # a distal bend is nearly invisible to joint-space torque innovation
    # (measured: res even fell) — the tripwire is the KINEMATIC contract:
    # tree-predicted gravity direction at the IMU vs the accelerometer
    mis_healthy = 0.9      # measured healthy bound (printed below on re-run)
    mis = gravity_contract(base, tree0, g0, qz)
    tripped = mis > 2.0
    print(f"S-A bend: gravity-contract mismatch {mis:.1f} deg "
          f"-> {'STRUCTURE SUSPECT declared' if tripped else 'missed (BUG)'}")
    assert tripped

    # re-probe the structure, diff the invariant signature, localize
    axes1, pts1, g1 = discover(base)
    a1, d1 = invariants(axes1, pts1)
    dang = np.abs(a1 - a0)
    culprit = int(np.argmax(dang))
    print(f"  invariant diff [deg]: {np.round(dang, 2)}")
    print(f"  LOCALIZED: the joint {culprit}-{culprit+1} mount changed by "
          f"{dang[culprit]:.1f} deg (injected: 5.0 deg bend of the wrist-1 "
          f"mount = axis 3 tilted relative to axis 2)")
    assert culprit == 2 and abs(dang[culprit] - 5.0) < 1.0
    for k in range(base.n - 1):
        if k != culprit:
            assert dang[k] < 1.0

    # re-declare the tree and recover
    tree1 = SpatialTree(axes1, [pts1[0]] + [pts1[i] - pts1[i - 1]
                                            for i in range(1, base.n)])
    qz1 = base.read()[0].copy()
    rms_pd1, rms_ff1, D1 = identify_and_track(base, tree1, g1, qzero=qz1)
    print(f"  re-declared + re-identified: FF {rms_ff1:.3f} rad "
          f"(x{rms_pd1/rms_ff1:.1f}), res={D1.resEma:.2f}")
    assert D1.resEma < 0.5 and rms_ff1 < rms_pd1 / 5

    # =========== S-B: SEIZE wrist_1, silently ===========
    m.body_quat[w1] = quat0                       # un-bend for a clean scenario
    mujoco.mj_setConst(m, base.data)
    dof = base.vadr[3]
    m.dof_frictionloss[dof] = 400.0               # the joint is stuck solid

    # the probe: command a wiggle on every joint, watch the encoders answer
    seized = []
    for j in range(base.n):
        q_hist = []
        for i in range(int(2.0 / DT)):
            tgt = base.qref.copy()
            tgt[j] += 0.25 * np.sin(2.2 * i * DT)
            base.step(base.pd_hold(tgt))
            q_hist.append(base.read()[0][j])
        amp = np.max(q_hist) - np.min(q_hist)
        if amp < 0.15:
            seized.append((j, amp))
    assert len(seized) == 1 and seized[0][0] == 3
    print(f"S-B seize: joint {seized[0][0]} named SEIZED "
          f"(commanded 0.25 rad wiggle, encoder answered {seized[0][1]*1000:.1f} mrad)"
          f" — rebuilding as a {base.n-1}-joint machine")

    sub = SubsetRobot(base, [0, 1, 2, 4, 5])
    axes2, pts2, g2 = discover(sub)
    tree2 = SpatialTree(axes2, [pts2[0]] + [pts2[i] - pts2[i - 1]
                                            for i in range(1, sub.n)])
    rms_pd2, rms_ff2, D2 = identify_and_track(sub, tree2, g2,
                                              qzero=sub.read()[0].copy())
    print(f"  5-joint recovery: FF {rms_ff2:.3f} rad (x{rms_pd2/rms_ff2:.1f}), "
          f"res={D2.resEma:.2f}")
    assert D2.resEma < 0.5 and rms_ff2 < rms_pd2 / 5

    print("usk_sd3_sabotage: OK — damage discovered, localized, named, survived")


if __name__ == "__main__":
    main()
