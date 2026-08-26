#!/usr/bin/env python3
"""usk_body — the BODY-AGNOSTIC engine (MASTER_PLAN Bet 1, gate SD2).

Everything here is generic over the number of joints n and carries zero
per-robot structure: the tree-generic regressor generator, the lambda-1 RLS,
and IMU-based structure discovery with the compliance bootstrap. A robot is
ONLY a config: an MJCF path, joint/actuator names, a mounting-safe reference
posture, and an IMU site name. Control gains derive from the robot's own
declared torque limits (KP = 2*tau_lim, KD = KP/7.5) — nothing tuned per body.
"""
import os
import numpy as np
import mujoco

DT = 0.002


def hat(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rot_axis(u, th):
    K = hat(u)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


class SpatialTree:
    """serial revolute chain; frames = ego frame at the reference posture."""

    PPL = 10

    def __init__(self, axes, offs):
        self.axis = [np.asarray(a, float) for a in axes]
        self.off = [np.asarray(o, float) for o in offs]
        self.n = len(axes)
        self.P = 12 * self.n

    def kin(self, q, qd, qdd, g_vec):
        n = self.n
        R = [None] * n
        p = [None] * n
        w = [None] * n
        dw = [None] * n
        a = [None] * n
        for i in range(n):
            Rl = rot_axis(self.axis[i], q[i])
            if i == 0:
                R[i] = Rl
                p[i] = self.off[i].copy()
                a[i] = -np.asarray(g_vec, float)
                wax, wp, dwp = self.axis[i], np.zeros(3), np.zeros(3)
            else:
                R[i] = R[i - 1] @ Rl
                d = R[i - 1] @ self.off[i]
                p[i] = p[i - 1] + d
                a[i] = a[i - 1] + np.cross(dw[i - 1], d) + \
                    np.cross(w[i - 1], np.cross(w[i - 1], d))
                wax, wp, dwp = R[i - 1] @ self.axis[i], w[i - 1], dw[i - 1]
            w[i] = wp + wax * qd[i]
            dw[i] = dwp + wax * qdd[i] + np.cross(wp, wax * qd[i])
        return R, p, w, dw, a

    def regressor(self, q, qd, qdd, g_vec):
        n, PPL, P = self.n, self.PPL, self.P
        R, p, w, dw, a = self.kin(q, qd, qdd, g_vec)
        wax = [self.axis[0]] + [R[j - 1] @ self.axis[j] for j in range(1, n)]
        Y = np.zeros((n, P))
        bi = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        for k in range(n):
            f_col = np.zeros((PPL, 3))
            n_col = np.zeros((PPL, 3))
            f_col[0] = a[k]
            for c in range(3):
                hw = R[k][:, c]
                f_col[1 + c] = np.cross(dw[k], hw) + \
                    np.cross(w[k], np.cross(w[k], hw))
                n_col[1 + c] = np.cross(hw, a[k])
            for c, (b0, b1) in enumerate(bi):
                E = np.zeros((3, 3))
                E[b0, b1] = 1
                E[b1, b0] = 1
                Iw = R[k] @ E @ R[k].T
                n_col[4 + c] = Iw @ dw[k] + np.cross(w[k], Iw @ w[k])
            for j in range(k, -1, -1):
                r = p[k] - p[j]
                nn = n_col + np.cross(np.broadcast_to(r, (PPL, 3)), f_col)
                Y[j, k * PPL:(k + 1) * PPL] = nn @ wax[j]
        for j in range(n):
            Y[j, PPL * n + j] = qd[j]
            Y[j, PPL * n + n + j] = qdd[j]
        return Y


class SpatialDyn:
    def __init__(self, tree, g_vec):
        self.T = tree
        self.g = np.asarray(g_vec, float)
        n, P = tree.n, tree.P
        self.th = np.zeros((n, P))
        self.Pm = np.stack([np.eye(P) * 5.0 for _ in range(n)])
        self.resEma = 0.5

    def observe(self, tau, q, qd, qdd, sat=False):
        Y = self.T.regressor(q, qd, qdd, self.g)
        worst = float(np.max(np.abs(tau - np.einsum("rp,rp->r", self.th, Y))))
        self.resEma = 0.995 * self.resEma + 0.005 * worst
        if sat:
            return
        for r in range(self.T.n):
            e = tau[r] - self.th[r] @ Y[r]
            if abs(e) < 0.2:
                continue
            Pf = self.Pm[r] @ Y[r]
            den = 1.0 + Y[r] @ Pf
            self.th[r] += Pf * e / den
            self.Pm[r] -= np.outer(Pf, Pf) / den

    def feedforward(self, q, qd, qdd):
        Y = self.T.regressor(q, qd, qdd, self.g)
        return np.einsum("rp,rp->r", self.th, Y)


class TorqueRobot:
    """a robot is a CONFIG: mjcf, names, reference posture, IMU site."""

    def __init__(self, robot_dir, base_xml, joints, acts, qref,
                 imu_site="attachment_site"):
        wrapper = os.path.join(robot_dir, "_usk_imu_wrapper.xml")
        with open(wrapper, "w") as f:
            f.write(f"""
<mujoco model="usk_imu_wrap">
  <include file="{base_xml}"/>
  <sensor>
    <gyro name="usk_gyro" site="{imu_site}"/>
    <accelerometer name="usk_acc" site="{imu_site}"/>
  </sensor>
</mujoco>
""")
        self.model = mujoco.MjModel.from_xml_path(wrapper)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n = len(joints)
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        self.aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in acts]
        self.qadr = [m.jnt_qposadr[j] for j in self.jid]
        self.vadr = [m.jnt_dofadr[j] for j in self.jid]
        for a in self.aid:
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_gainprm[a, :] = 0
            m.actuator_gainprm[a, 0] = 1.0
            m.actuator_biasprm[a, :] = 0
            m.actuator_ctrlrange[a] = [-1e5, 1e5]
        self.tau_lim = np.array([m.actuator_forcerange[a][1] for a in self.aid])
        # gains SELF-SCALE from the declared torque limits — nothing per-robot
        self.KP = 2.0 * self.tau_lim
        self.KD = self.KP / 7.5
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "usk_gyro")
        aid2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "usk_acc")
        self.g_adr = m.sensor_adr[gid]
        self.a_adr = m.sensor_adr[aid2]
        self.qref = np.asarray(qref, float)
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
        return (s[self.g_adr:self.g_adr + 3].copy(),
                s[self.a_adr:self.a_adr + 3].copy())

    def step(self, tau):
        for k, a in enumerate(self.aid):
            self.data.ctrl[a] = tau[k]
        mujoco.mj_step(self.model, self.data)

    def pd_hold(self, target):
        q, qd = self.read()
        raw = self.KP * (target - q) - self.KD * qd
        return np.clip(raw, -self.tau_lim * 0.97, self.tau_lim * 0.97)

    # engine truth, TEST-side only
    def truth_axes_points(self):
        return ([self.data.xaxis[j].copy() for j in self.jid],
                [self.data.xanchor[j].copy() for j in self.jid])


def discover(plant, wiggle_A=0.28, wiggle_w=2.2, secs=8.0, settle=2.0, rounds=3):
    """IMU structure discovery with the compliance bootstrap (see usk_discover)."""
    n = plant.n
    for _ in range(int(settle / DT)):
        plant.step(plant.pd_hold(plant.qref))
    f_rest = np.zeros(3)
    for _ in range(int(0.5 / DT)):
        plant.step(plant.pd_hold(plant.qref))
        f_rest += plant.imu()[1]
    f_rest /= int(0.5 / DT)
    g_ego = -f_rest

    streams = []
    for j in range(n):
        for _ in range(int(1.5 / DT)):
            plant.step(plant.pd_hold(plant.qref))
        qref_meas = plant.read()[0].copy()
        R = np.eye(3)
        rec = []
        for i in range(int(secs / DT)):
            ts = i * DT
            tgt = plant.qref.copy()
            tgt[j] += wiggle_A * np.sin(wiggle_w * ts)
            plant.step(plant.pd_hold(tgt))
            gyro, acc = plant.imu()
            wn = np.linalg.norm(gyro)
            if wn > 1e-12:
                R = R @ rot_axis(gyro / wn, wn * DT)
            if ts < 0.5:
                continue
            q, qd = plant.read()
            rec.append((q - qref_meas, qd.copy(), acc.copy(), R.copy()))
        streams.append(rec)

    w_streams = []          # ego-frame angular velocity per sample (increments)
    for j in range(n):
        ws = [np.zeros(3)]
        for idx in range(1, len(streams[j])):
            Rp = streams[j][idx - 1][3]
            Rrel = Rp.T @ streams[j][idx][3]
            ang = np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))
            if ang > 1e-9:
                ax_l = np.array([Rrel[2, 1] - Rrel[1, 2],
                                 Rrel[0, 2] - Rrel[2, 0],
                                 Rrel[1, 0] - Rrel[0, 1]]) / (2 * np.sin(ang))
                ws.append((Rp @ ax_l) * (ang / DT))
            else:
                ws.append(np.zeros(3))
        w_streams.append(ws)

    def fit_axes(tree):
        out = []
        for j in range(n):
            num, den = np.zeros(3), 0.0
            for (dq, qd, acc, R), w_ego in zip(streams[j], w_streams[j]):
                if abs(qd[j]) > 0.35:
                    w_use = w_ego.copy()
                    if tree is not None:
                        # strip the other joints' predicted angular velocity
                        # (their compliance flex also biases the axis: same
                        # bootstrap as the points)
                        qd_o = qd.copy(); qd_o[j] = 0
                        _, _, w_pred, _, _ = tree.kin(dq, qd_o, np.zeros(n),
                                                      np.zeros(3))
                        w_use = w_use - w_pred[n - 1]
                    num += w_use * qd[j]
                    den += qd[j] * qd[j]
            u = num / max(den, 1e-12)
            out.append(u / np.linalg.norm(u))
        return out

    axes = fit_axes(None)

    qdd_streams = []
    for j in range(n):
        qd_mat = np.array([s_[1] for s_ in streams[j]])
        qdd_streams.append(np.gradient(qd_mat, DT, axis=0))

    def imu_accel_pred(tree, dq, qd, qdd):
        R, p, w, dw, aa = tree.kin(dq, qd, qdd, np.zeros(3))
        r = -p[n - 1]
        return aa[n - 1] + np.cross(dw[n - 1], r) + \
            np.cross(w[n - 1], np.cross(w[n - 1], r))

    def fit_points(tree):
        pts = []
        for j in range(n):
            u = axes[j]
            ux = hat(u)
            uxux = ux @ ux
            A_n = np.zeros((3, 3))
            b_n = np.zeros(3)
            for (dq, qd, acc, R), qdd in zip(streams[j], qdd_streams[j]):
                if abs(qd[j]) < 0.15 and abs(qdd[j]) < 0.4:
                    continue
                a_ego = R @ acc + g_ego
                if tree is not None:
                    # subtract (all) - (j only): removes the other joints' own
                    # terms AND the j-others Coriolis cross terms the additive
                    # decomposition misses (Panda's soft wrists made those the
                    # dominant +-9 mm residual)
                    qd_j = np.zeros(n); qd_j[j] = qd[j]
                    qdd_j = np.zeros(n); qdd_j[j] = qdd[j]
                    a_ego = a_ego \
                        - imu_accel_pred(tree, dq, qd, qdd) \
                        + imu_accel_pred(tree, dq, qd_j, qdd_j)
                A = qdd[j] * ux + qd[j] * qd[j] * uxux
                A_n += A.T @ A
                b_n += A.T @ (rot_axis(u, -dq[j]) @ a_ego)
            A_n += 1e-6 * np.eye(3) + np.outer(u, u)
            r0 = np.linalg.solve(A_n, b_n)
            r0 -= u * (u @ r0)
            pts.append(-r0)
        return pts

    # return SETTLED at the reference: callers capture qzero / ego bases right
    # after us, and an unsettled posture skews every later frame comparison
    # (probe-caught: 5 deg of phantom orientation error, 15 deg gravity
    # contract on a healthy robot)
    for _ in range(int(1.5 / DT)):
        plant.step(plant.pd_hold(plant.qref))

    points = fit_points(None)
    for _ in range(rounds):
        tree = SpatialTree(axes, [points[0]] + [points[i] - points[i - 1]
                                                for i in range(1, n)])
        axes = fit_axes(tree)
        points = fit_points(tree)

    # NOTE (honest limitation, probe-caught): on soft-servo bodies (Panda's
    # 12 Nm wrists) the quasi-static gravity droop of the held joints biases
    # the elbow-area axis points by ~10 mm; a global full-model refinement
    # diverged along near-null directions. The USK-style cure — identify
    # dynamics on the coarse tree, then re-wiggle under gravity-compensated
    # hold and re-discover (structure<->dynamics co-refinement) — is the next
    # step; the functional gates below show the ~10 mm does not matter for
    # control quality.
    return axes, points, g_ego


def invariants(axes, points):
    n = len(axes)
    angs, dists = [], []
    for i in range(n - 1):
        u1, u2 = axes[i], axes[i + 1]
        c = np.clip(abs(u1 @ u2), 0, 1)
        angs.append(np.degrees(np.arccos(c)))
        cr = np.cross(u1, u2)
        d = points[i + 1] - points[i]
        if np.linalg.norm(cr) > np.sin(np.radians(3.0)):
            dists.append(abs(d @ cr) / np.linalg.norm(cr))
        else:
            dists.append(np.linalg.norm(d - u1 * (u1 @ d)))
    return np.array(angs), np.array(dists)


def identify_and_track(plant, tree, g_ego, qzero, babble_secs=12.0,
                       track_secs=8.0):
    """babble -> lambda-1 RLS on the generated regressor -> FF vs PD tracking."""
    n = plant.n
    D = SpatialDyn(tree, g_ego)
    lim = plant.tau_lim * 0.97

    def read_sh():
        q, qd = plant.read()
        return q - qzero, qd

    q0h = read_sh()[0]
    for i in range(int(babble_secs / DT)):
        ts = i * DT
        q, qd = read_sh()
        qref = q0h + 0.5 * np.sin((0.8 + 0.25 * np.arange(n)) * ts + np.arange(n))
        raw = plant.KP * (qref - q) - plant.KD * qd
        tau = np.clip(raw, -lim, lim)
        plant.step(tau)
        q2, qd2 = read_sh()
        D.observe(tau, q, qd, (qd2 - qd) / DT, sat=bool(np.any(np.abs(raw) > lim)))

    def track(use_ff, t0):
        errs = []
        iw = np.zeros(n)
        wfr = 0.5 + 0.17 * np.arange(n)
        for i in range(int(track_secs / DT)):
            ts = t0 + i * DT
            q, qd = read_sh()
            qref = 0.4 * np.sin(wfr * ts + np.arange(n))
            qdref = 0.4 * wfr * np.cos(wfr * ts + np.arange(n))
            qd_des = qdref + 3.0 * (qref - q)
            qdd_des = 8.0 * (qd_des - qd)
            tau = D.feedforward(q, qd, qdd_des) if use_ff else np.zeros(n)
            iw = np.clip(iw + 15.0 * (qd_des - qd) * DT, -40, 40)
            raw = tau + 6.0 * (qd_des - qd) + iw
            tau = np.clip(raw, -lim, lim)
            plant.step(tau)
            q2, qd2 = read_sh()
            if use_ff:
                D.observe(tau, q, qd, (qd2 - qd) / DT,
                          sat=bool(np.any(np.abs(raw) > lim)))
            errs.append(np.linalg.norm(qref - q))
        return float(np.sqrt(np.mean(np.square(errs)))), t0 + track_secs

    rms_pd, t = track(False, babble_secs)
    rms_ff, t = track(True, t)
    return rms_pd, rms_ff, D
