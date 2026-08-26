#!/usr/bin/env python3
"""SD1 — STRUCTURE DISCOVERY FROM RAW MOTION (MASTER_PLAN, Bet 1).

The robot derives its own kinematic tree with NO kinematic knowledge at all:
no q=0 engine probe, no axes, no offsets, no world frame. Its only windows:
joint encoders and ONE 6-axis IMU (gyro + accelerometer) on the wrist — the
sensor every real arm can carry.

Protocol (all quantities live in the IMU's own reference frame at rest —
a fully ego-frame model; the engine's world is never consulted):
  - at rest: the accelerometer reads -g  ->  gravity in the ego frame
  - wiggle each joint alone (encoders drive the excitation):
      gyro direction / encoder rate      ->  the joint AXIS direction
      centripetal accel at zero-crossing ->  the closest AXIS POINT
      (orientation tracked by integrating the gyro during the wiggle)
  - assemble the tree (serial order = actuator order, declared), feed it to
    the SAME generated-regressor identifier as usk_spatial_ur5e.py.

Gates:
  D1  frame-INVARIANT structure comparison vs engine truth: consecutive
      inter-axis angles within 2 deg, inter-axis line distances within 5 mm
  D2  the payoff: identification on the DISCOVERED tree — res < 0.5 and
      feedforward tracking >= 5x better than PD-only (the U1 experiment,
      now with zero kinematic input of any kind)

Run:  python3.11 mujoco/usk_discover.py
"""
import os
import numpy as np
import mujoco

from usk_spatial_ur5e import (SpatialTree, SpatialDyn, rot_axis, hat,
                              JOINTS, ACTS, N, DT, KP, KD)
import usk_spatial_ur5e as U

HERE = os.path.dirname(os.path.abspath(__file__))
WRAPPER = os.path.join(HERE, "mujoco_menagerie", "universal_robots_ur5e",
                       "_usk_imu_wrapper.xml")

WRAPPER_XML = """
<mujoco model="ur5e_imu">
  <include file="scene.xml"/>
  <sensor>
    <gyro name="imu_gyro" site="attachment_site"/>
    <accelerometer name="imu_acc" site="attachment_site"/>
  </sensor>
</mujoco>
"""


class UR5eIMU:
    def __init__(self):
        with open(WRAPPER, "w") as f:
            f.write(WRAPPER_XML)
        self.model = mujoco.MjModel.from_xml_path(WRAPPER)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
        self.aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in ACTS]
        self.qadr = [m.jnt_qposadr[j] for j in self.jid]
        self.vadr = [m.jnt_dofadr[j] for j in self.jid]
        for a in self.aid:
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_gainprm[a, :] = 0
            m.actuator_gainprm[a, 0] = 1.0
            m.actuator_biasprm[a, :] = 0
            m.actuator_ctrlrange[a] = [-500, 500]
        self.tau_lim = np.array([m.actuator_forcerange[a][1] for a in self.aid])
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        aid2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_acc")
        self.g_adr = m.sensor_adr[gid]
        self.a_adr = m.sensor_adr[aid2]
        # reference posture: the crane pose (floor-safe, probe-caught earlier)
        self.qref = np.array([0.0, -1.0, -1.4, -0.7, 1.57, 0.5])
        self.data.qpos[:] = 0
        for k, qa in enumerate(self.qadr):
            self.data.qpos[qa] = self.qref[k]
        mujoco.mj_forward(m, self.data)

    def read(self):
        q = np.array([self.data.qpos[qa] for qa in self.qadr])
        qd = np.array([self.data.qvel[va] for va in self.vadr])
        return q, qd

    def imu(self):
        s = self.data.sensordata
        return s[self.g_adr:self.g_adr + 3].copy(), s[self.a_adr:self.a_adr + 3].copy()

    def step(self, tau):
        for k, a in enumerate(self.aid):
            self.data.ctrl[a] = tau[k]
        mujoco.mj_step(self.model, self.data)

    # engine truth, TEST-side only (for the D1 comparison)
    def truth_axes_points(self):
        # measured at the same reference posture the discovery runs at
        return ([self.data.xaxis[j].copy() for j in self.jid],
                [self.data.xanchor[j].copy() for j in self.jid])


def pd_hold(plant, target, tau_extra=None):
    q, qd = plant.read()
    raw = KP * (target - q) - KD * qd
    if tau_extra is not None:
        raw = raw + tau_extra
    lim = plant.tau_lim * 0.97
    return np.clip(raw, -lim, lim)


def discover(plant, wiggle_A=0.28, wiggle_w=2.2, secs=8.0, settle=2.0,
             rounds=3):
    """returns (axes, points, g_ego) in the IMU frame at the reference posture.

    The naive per-joint estimator is biased ~x1.3: PD-held joints flex under
    the wiggle's reaction torques IN PHASE with qdd (probe-caught), which
    masquerades as a different lever arm.  Their encoders measure that flex,
    so a bootstrap fixes it: fit -> build tree -> subtract the predicted
    contribution of the OTHER joints' measured motion -> refit."""
    from usk_spatial_ur5e import SpatialTree
    for _ in range(int(settle / DT)):
        plant.step(pd_hold(plant, plant.qref))
    f_rest = np.zeros(3)
    for _ in range(int(0.5 / DT)):
        plant.step(pd_hold(plant, plant.qref))
        f_rest += plant.imu()[1]
    f_rest /= int(0.5 / DT)
    g_ego = -f_rest

    # ---- record one wiggle stream per joint: ALL encoders + IMU + tracked R ----
    streams = []
    for j in range(N):
        for _ in range(int(1.5 / DT)):
            plant.step(pd_hold(plant, plant.qref))
        qref_meas = plant.read()[0].copy()
        R = np.eye(3)
        rec = []
        for i in range(int(secs / DT)):
            ts = i * DT
            tgt = plant.qref.copy()
            tgt[j] += wiggle_A * np.sin(wiggle_w * ts)
            plant.step(pd_hold(plant, tgt))
            gyro, acc = plant.imu()
            wn = np.linalg.norm(gyro)
            if wn > 1e-12:
                R = R @ rot_axis(gyro / wn, wn * DT)
            if ts < 0.5:
                continue
            q, qd = plant.read()
            rec.append((q - qref_meas, qd.copy(), acc.copy(), R.copy()))
        streams.append(rec)

    # ---- axes: ego angular velocity (from orientation increments) / rate ----
    axes = []
    for j in range(N):
        num, den = np.zeros(3), 0.0
        for idx in range(1, len(streams[j])):
            dq, qd, acc, R = streams[j][idx]
            if abs(qd[j]) > 0.35:
                Rp = streams[j][idx - 1][3]
                Rrel = Rp.T @ R
                ang = np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))
                if ang > 1e-9:
                    ax_l = np.array([Rrel[2, 1] - Rrel[1, 2],
                                     Rrel[0, 2] - Rrel[2, 0],
                                     Rrel[1, 0] - Rrel[0, 1]]) / (2 * np.sin(ang))
                    num += (Rp @ ax_l) * (ang / DT) * qd[j]
                    den += qd[j] * qd[j]
        u = num / max(den, 1e-12)
        axes.append(u / np.linalg.norm(u))

    # per-stream qdd for every joint (encoder-differenced)
    qdd_streams = []
    for j in range(N):
        qd_mat = np.array([s_[1] for s_ in streams[j]])       # (T, N)
        qdd_streams.append(np.gradient(qd_mat, DT, axis=0))

    def imu_accel_pred(tree, dq, qd, qdd):
        """motion-only accel (no gravity) of the ego-origin point on the last
        link, from the current tree estimate and MEASURED joint motion."""
        R, p, w, dw, aa = tree.kin(dq, qd, qdd, g_vec=np.zeros(3))
        r = -p[N - 1]                     # ego origin relative to last frame
        return aa[N - 1] + np.cross(dw[N - 1], r) + \
            np.cross(w[N - 1], np.cross(w[N - 1], r))

    def fit_points(tree):
        pts = []
        for j in range(N):
            u = axes[j]
            ux = hat(u)
            uxux = ux @ ux
            A_n = np.zeros((3, 3))
            b_n = np.zeros(3)
            for (dq, qd, acc, R), qdd in zip(streams[j], qdd_streams[j]):
                if abs(qd[j]) < 0.15 and abs(qdd[j]) < 0.4:
                    continue
                a_ego = R @ acc + g_ego
                if tree is not None:      # strip the other joints' contribution
                    qd_o = qd.copy(); qd_o[j] = 0
                    qdd_o = qdd.copy(); qdd_o[j] = 0
                    a_ego = a_ego - imu_accel_pred(tree, dq, qd_o, qdd_o)
                A = qdd[j] * ux + qd[j] * qd[j] * uxux
                A_n += A.T @ A
                b_n += A.T @ (rot_axis(u, -dq[j]) @ a_ego)
            A_n += 1e-6 * np.eye(3) + np.outer(u, u)
            r0 = np.linalg.solve(A_n, b_n)
            r0 -= u * (u @ r0)
            pts.append(-r0)
        return pts

    points = fit_points(None)
    for _ in range(rounds):
        tree = SpatialTree(axes, [points[0]] + [points[i] - points[i - 1]
                                                for i in range(1, N)])
        points = fit_points(tree)
    return axes, points, g_ego


def invariants(axes, points):
    """frame-invariant structure signature: consecutive inter-axis angles and
    inter-axis line distances."""
    angs, dists = [], []
    for i in range(N - 1):
        u1, u2 = axes[i], axes[i + 1]
        c = np.clip(abs(u1 @ u2), 0, 1)            # unsigned (axis sign free)
        angs.append(np.degrees(np.arccos(c)))
        cr = np.cross(u1, u2)
        d = points[i + 1] - points[i]
        # the skew-lines formula divides by sin(angle) and explodes for the
        # near-parallel axes a real arm is full of — below 3 deg use the
        # parallel branch (perpendicular offset), the well-conditioned metric
        if np.linalg.norm(cr) > np.sin(np.radians(3.0)):
            dists.append(abs(d @ cr) / np.linalg.norm(cr))
        else:
            dists.append(np.linalg.norm(d - u1 * (u1 @ d)))
    return np.array(angs), np.array(dists)


def main():
    plant = UR5eIMU()
    axes, points, g_ego = discover(plant)
    print(f"discovered gravity in the ego frame: |g|={np.linalg.norm(g_ego):.3f} m/s^2")

    # ---- D1: frame-invariant comparison vs engine truth ----
    t_axes, t_pts = plant.truth_axes_points()
    a_d, d_d = invariants(axes, points)
    a_t, d_t = invariants(t_axes, t_pts)
    print("consecutive axis angles [deg]:  discovered", np.round(a_d, 1),
          "\n                                truth     ", np.round(a_t, 1))
    print("axis line distances [mm]:       discovered", np.round(d_d * 1000, 1),
          "\n                                truth     ", np.round(d_t * 1000, 1))
    ang_err = np.max(np.abs(a_d - a_t))
    dist_err = np.max(np.abs(d_d - d_t)) * 1000
    print(f"D1 structure: max angle err {ang_err:.2f} deg, max line-dist err {dist_err:.1f} mm")
    assert ang_err < 2.0 and dist_err < 5.0

    # ---- D2: identify + track on the DISCOVERED tree, ego gravity ----
    tree = SpatialTree(axes, [points[0]] + [points[i] - points[i - 1]
                                            for i in range(1, N)])
    # the ego frame's reference is the CURRENT posture, not qpos=0: shift the
    # encoder zero so the tree convention (frames = ego frame at q=0) holds
    qzero = plant.qref.copy()
    U.G = g_ego                                    # the identifier's gravity IS the discovered one

    class Shifted:
        def __init__(self, p):
            self.p = p
            self.tau_lim = p.tau_lim
            self.home = np.zeros(N)
        def read(self):
            q, qd = self.p.read()
            return q - qzero, qd
        def step(self, tau):
            self.p.step(tau)
            q, qd = self.read()
            return q, qd, None
    sh = Shifted(plant)

    D = SpatialDyn(tree)
    lim = plant.tau_lim * 0.97
    q0h = sh.read()[0]
    qd_prev = sh.read()[1]
    for i in range(int(12.0 / DT)):
        ts = i * DT
        q, qd = sh.read()
        qref = q0h + 0.5 * np.sin((0.8 + 0.25 * np.arange(N)) * ts + np.arange(N))
        raw = KP * (qref - q) - KD * qd
        tau = np.clip(raw, -lim, lim)
        sh.step(tau)
        q2, qd2 = sh.read()
        D.observe(tau, q, qd, (qd2 - qd) / DT, sat=bool(np.any(np.abs(raw) > lim)))
    (void := None)

    def track(use_ff, t0, secs=8.0):
        errs = []
        iw = np.zeros(N)
        wfr = np.array([0.5, 0.7, 0.9, 1.1, 1.3, 1.5])
        for i in range(int(secs / DT)):
            ts = t0 + i * DT
            q, qd = sh.read()
            qref = 0.4 * np.sin(wfr * ts + np.arange(N))
            qdref = 0.4 * wfr * np.cos(wfr * ts + np.arange(N))
            qd_des = qdref + 3.0 * (qref - q)
            qdd_des = 8.0 * (qd_des - qd)
            tau = D.feedforward(q, qd, qdd_des) if use_ff else np.zeros(N)
            iw = np.clip(iw + 15.0 * (qd_des - qd) * DT, -40, 40)
            raw = tau + 6.0 * (qd_des - qd) + iw
            tau = np.clip(raw, -lim, lim)
            sh.step(tau)
            q2, qd2 = sh.read()
            if use_ff:
                D.observe(tau, q, qd, (qd2 - qd) / DT,
                          sat=bool(np.any(np.abs(raw) > lim)))
            errs.append(np.linalg.norm(qref - q))
        return float(np.sqrt(np.mean(np.square(errs)))), t0 + secs

    rms_pd, t = track(False, 12.0)
    rms_ff, t = track(True, t)
    print(f"D2 discovered-tree identification: PD-only {rms_pd:.3f} rad | "
          f"+USK FF {rms_ff:.3f} rad | x{rms_pd/rms_ff:.1f}  res={D.resEma:.2f}")
    assert rms_ff < rms_pd / 5
    assert D.resEma < 0.5
    print("usk_discover: OK — the robot derived its own body from one IMU "
          "and its encoders")


if __name__ == "__main__":
    main()
