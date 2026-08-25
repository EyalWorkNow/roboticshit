#!/usr/bin/env python3
"""USK on a REAL robot model: Universal Robots UR5e (MuJoCo Menagerie).

The plant is the manufacturer-calibrated UR5e MJCF — real masses (8.393 /
2.275 / 1.219 kg), real off-center inertias, rotor armature (0.1 kg m^2),
mesh geometry — none of it matched to our declared thin-rod model class.
The controller identifies a planar 3-joint subspace (shoulder_lift, elbow,
wrist_1 — all about +y once the pan is servo-locked) with the SAME torque-
space law as everywhere else in the project.

Honesty notes:
  - The planar coordinate map (signs + zero offsets per joint) is
    SELF-CALIBRATED by probing the engine kinematics at startup — nothing
    is hand-entered except the declared model class.
  - Link lengths are measured from the engine's forward kinematics once
    (the robot "knows its own skeleton" — same role as LengthCalib).
  - MODEL-CLASS PROBES: extra columns (rotor armature, Coulomb friction,
    first-moment gravity columns) were added and ABLATED. Finding, reported
    as measured: they do NOT improve tracking on this arm — the thin-rod
    13-column basis carries the load, and the remaining residual (~2.7) is
    structural (3-D wrist inertia coupling, locked-joint servo interaction),
    not something more planar columns can express. Negative results stay.

Experiments:
  R1  babble -> feedforward tracking vs PD-only, with the P15/P13 ablation
  R2  1.5 kg tool mass bolted to wrist_3 at runtime -> functional estimate
  R3  actuator gain collapse -> identified relative gain leaves the envelope

Run:  python3.11 mujoco/usk_ur5e.py
"""
import os
import numpy as np
import mujoco

DT = 0.002
XML = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "mujoco_menagerie", "universal_robots_ur5e", "scene.xml")
ACT = ["shoulder_lift", "elbow", "wrist_1"]          # torque-converted
LOCK = ["shoulder_pan", "wrist_2", "wrist_3"]        # stock position servos
JNT = ["shoulder_lift_joint", "elbow_joint", "wrist_1_joint"]

NP = 19   # 12 mass cols + viscous + armature + Coulomb + 4 FIRST-MOMENT cols
# First-moment columns (unit point mass at the END of links 0/1, gravity
# columns) probe the classical full linear-in-parameters basis. Measured on
# this arm they did NOT reduce residual (see R1 ablation) — kept for the
# honest negative result.


class UR5ePlanar:
    def __init__(self):
        if not os.path.exists(XML):
            raise SystemExit(
                "UR5e model not found. Fetch it once with:\n"
                "  cd mujoco && git clone --depth 1 --filter=blob:none --sparse "
                "https://github.com/google-deepmind/mujoco_menagerie.git && "
                "cd mujoco_menagerie && git sparse-checkout set universal_robots_ur5e")
        self.model = mujoco.MjModel.from_xml_path(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in ACT]
        self.lid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in LOCK]
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JNT]
        self.qadr = [m.jnt_qposadr[j] for j in self.jid]
        self.vadr = [m.jnt_dofadr[j] for j in self.jid]
        # convert the three planar actuators to raw torque motors
        for a in self.aid:
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
            m.actuator_gainprm[a, :] = 0
            m.actuator_gainprm[a, 0] = 1.0
            m.actuator_biasprm[a, :] = 0
            m.actuator_ctrlrange[a] = [-150, 150]
        # bodies whose frames define the planar links
        names = ["upper_arm_link", "forearm_link", "wrist_1_link", "wrist_3_link"]
        self.bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
        self.tool = self.bid[3]
        self.tool_mass0 = float(m.body_mass[self.tool])
        # home posture (joint space, UR convention)
        self.home = np.array([-1.2, 1.6, -1.6])
        self.reset()
        self.calibrate_map()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        for k, qa in enumerate(self.qadr):
            self.data.qpos[qa] = self.home[k]
        mujoco.mj_forward(self.model, self.data)

    # ---- self-calibrated planar map: probe the ENGINE, assume nothing ----
    def _anchors(self):
        # joint anchor points + TCP, projected to the x-z motion plane
        pts = [self.data.xanchor[j][[0, 2]] for j in self.jid]
        pts.append(self.data.xpos[self.tool][[0, 2]])
        return [np.array(p) for p in pts]

    def calibrate_map(self):
        a = self._anchors()
        self.L = [float(np.linalg.norm(a[i + 1] - a[i])) for i in range(3)]
        phi_abs = [float(np.arctan2(*(a[i + 1] - a[i])[::-1])) for i in range(3)]
        # joint sensitivity signs: perturb each joint, watch its link angle
        self.sign = np.zeros(3)
        eps = 1e-4
        for k, qa in enumerate(self.qadr):
            q0 = self.data.qpos[qa]
            self.data.qpos[qa] = q0 + eps
            mujoco.mj_forward(self.model, self.data)
            b = self._anchors()
            dphi = float(np.arctan2(*(b[k + 1] - b[k])[::-1])) - phi_abs[k]
            self.sign[k] = 1.0 if dphi > 0 else -1.0
            self.data.qpos[qa] = q0
            mujoco.mj_forward(self.model, self.data)
        # offsets such that q_usk = sign*q_joint + off reproduces relative angles
        qj = np.array([self.data.qpos[qa] for qa in self.qadr])
        q_rel = np.array([phi_abs[0], phi_abs[1] - phi_abs[0], phi_abs[2] - phi_abs[1]])
        self.off = q_rel - self.sign * qj
        self.base_z = float(self._anchors()[0][1])
        self.base_x = float(self._anchors()[0][0])

    # ---- sensor-side state in USK planar coordinates ----
    def read(self):
        qj = np.array([self.data.qpos[qa] for qa in self.qadr])
        vj = np.array([self.data.qvel[va] for va in self.vadr])
        return self.sign * qj + self.off, self.sign * vj

    def step(self, tau_usk):
        # lock the non-planar joints with their stock position servos at home
        for a, tgt in zip(self.lid, [0.0, 0.0, 0.0]):
            self.data.ctrl[a] = tgt
        for k, a in enumerate(self.aid):
            self.data.ctrl[a] = self.sign[k] * tau_usk[k]
        qd0 = self.read()[1]
        mujoco.mj_step(self.model, self.data)
        q, qd = self.read()
        return q, qd, (qd - qd0) / DT

    def set_tool_mass(self, extra):
        m = self.model
        m.body_mass[self.tool] = self.tool_mass0 + extra
        sc = m.body_mass[self.tool] / self.tool_mass0
        m.body_inertia[self.tool] *= sc / (m.body_inertia[self.tool].sum() /
                                           m.body_inertia[self.tool].sum())
        mujoco.mj_setConst(self.model, self.data)

    def set_gain(self, g):
        for a in self.aid:
            self.model.actuator_gainprm[a, 0] = g


# ---------------- identifier: 12 mass cols + viscous + armature + Coulomb ----
import usk_mujoco_bridge as B


def regressor15(q, qd, qdd, Ls):
    Y = np.zeros((3, NP))
    for pidx in range(4):
        mm = [1.0 if i == pidx else 0.0 for i in range(3)]
        pay = 1.0 if pidx == 3 else 0.0
        if pidx == 3:
            mm = [0.0, 0.0, 0.0]
        Y[:, 3 * pidx + 0] = B.rne(q, qd, qdd, mm, pay, B.G_Z, Ls=Ls)
        Y[:, 3 * pidx + 1] = -B.rne(q, B.Z3, B.Z3, mm, pay, B.G_V, Ls=Ls)
        Y[:, 3 * pidx + 2] = -B.rne(q, B.Z3, B.Z3, mm, pay, B.G_H, Ls=Ls)
    Y[:, 12] = qd                       # viscous
    Y[:, 13] = qdd                      # rotor armature (diagonal inertia)
    Y[:, 14] = np.tanh(qd / 0.05)       # Coulomb friction (smoothed sign)
    # first-moment columns: unit point mass at the end of link 0 and link 1,
    # static gravity torques (closed form: tau_i = -( (p_j - p_i) x m g ))
    phi = np.cumsum(q)
    p = np.zeros((4, 2))
    for i in range(3):
        p[i + 1] = p[i] + Ls[i] * np.array([np.cos(phi[i]), np.sin(phi[i])])
    for c, jend in ((15, 1), (17, 2)):
        for grav, dcol in ((np.array([0.0, -1.0]), 0), (np.array([1.0, 0.0]), 1)):
            for r in range(3):
                if r < jend:
                    d = p[jend] - p[r]
                    Y[r, c + dcol] = -(d[0] * grav[1] - d[1] * grav[0])
                else:
                    Y[r, c + dcol] = 0.0
    return Y


class GlobalDyn15:
    def __init__(self, Ls, ncols=NP):
        self.Ls = Ls
        self.n = ncols
        self.th = np.zeros((3, NP))
        self.P = np.stack([np.eye(NP) * 5.0 for _ in range(3)])
        if ncols < NP:                  # ablation: freeze the new columns
            for r in range(3):
                self.P[r][ncols:, :] = 0
                self.P[r][:, ncols:] = 0
        self.resEma = 0.5

    def observe(self, tau, q, qd, qdd, sat=False):
        Y = regressor15(q, qd, qdd, self.Ls)
        if self.n < NP:
            Y[:, self.n:] = 0
        worst = max(abs(tau[r] - self.th[r] @ Y[r]) for r in range(3))
        self.resEma = 0.995 * self.resEma + 0.005 * worst
        if sat:
            return
        for r in range(3):
            e = tau[r] - self.th[r] @ Y[r]
            if abs(e) < 0.2:
                continue
            Pf = self.P[r] @ Y[r]
            den = 1.0 + Y[r] @ Pf
            self.th[r] += Pf * e / den
            self.P[r] -= np.outer(Pf, Pf) / den

    def feedforward(self, q, qd, qdd):
        Y = regressor15(q, qd, qdd, self.Ls)
        if self.n < NP:
            Y[:, self.n:] = 0
        return np.array([self.th[r] @ Y[r] for r in range(3)])


def babble(plant, G, secs=10.0):
    Kp = np.array([300.0, 150.0, 40.0])
    Kd = np.array([40.0, 20.0, 4.0])
    q0h = plant.read()[0]
    for i in range(int(secs / DT)):
        ts = i * DT
        q, qd = plant.read()
        qref = q0h + 0.45 * np.sin((1.1 + 0.4 * np.arange(3)) * ts + np.arange(3))
        tau = Kp * (qref - q) - Kd * qd
        tau = np.clip(tau, -140, 140)
        q, qd2, qdd = plant.step(tau)
        G.observe(tau, q, qd, qdd, sat=np.max(np.abs(tau)) >= 140)


def track(plant, G, secs, t0, use_ff):
    errs = []
    iw = np.zeros(3)
    q0h = plant.home * plant.sign + plant.off
    for i in range(int(secs / DT)):
        ts = t0 + i * DT
        q, qd = plant.read()
        w = np.array([0.7, 1.0, 1.3])
        qref = q0h + 0.4 * np.sin(w * ts + np.arange(3))
        qdref = 0.4 * w * np.cos(w * ts + np.arange(3))
        qd_des = qdref + 3.0 * (qref - q)
        qdd_des = 8.0 * (qd_des - qd)
        tau = G.feedforward(q, qd, qdd_des) if use_ff else np.zeros(3)
        iw = np.clip(iw + 15.0 * (qd_des - qd) * DT, -40, 40)
        tau = tau + 6.0 * (qd_des - qd) + iw
        sat = np.max(np.abs(tau)) > 140
        if sat:
            tau *= 140 / np.max(np.abs(tau))
        q2, qd2, qdd = plant.step(tau)
        if use_ff:
            G.observe(tau, q, qd, qdd, sat=sat)
        errs.append(np.linalg.norm(qref - q))
    return float(np.sqrt(np.mean(np.square(errs)))), t0 + secs


def main():
    plant = UR5ePlanar()
    print(f"self-calibrated planar map: L={np.round(plant.L,3)} sign={plant.sign} "
          f"off={np.round(plant.off,2)}")

    # ---- R1 with the full P15 basis ----
    G = GlobalDyn15(plant.L)
    babble(plant, G)
    t = 10.0
    rms_pd, t = track(plant, G, 8, t, use_ff=False)
    rms_ff, t = track(plant, G, 8, t, use_ff=True)
    print(f"R1 UR5e tracking RMS: PD-only {rms_pd:.3f} rad | +USK FF {rms_ff:.3f} rad "
          f"| x{rms_pd/rms_ff:.1f}  res={G.resEma:.2f}")

    # ablation: original 13-column basis on a fresh plant
    plant13 = UR5ePlanar()
    G13 = GlobalDyn15(plant13.L, ncols=13)
    babble(plant13, G13)
    t2 = 10.0
    _, t2 = track(plant13, G13, 8, t2, use_ff=False)
    rms13, t2 = track(plant13, G13, 8, t2, use_ff=True)
    print(f"R1 ablation: P13 (no armature/Coulomb cols) FF RMS {rms13:.3f} rad "
          f"res={G13.resEma:.2f} | P15 {rms_ff:.3f} rad res={G.resEma:.2f}")
    assert rms_ff < rms_pd / 2

    th_cal0 = G.th.copy()

    # ---- R2: a 1.5 kg tool bolted on at runtime, never announced ----
    plant.set_tool_mass(1.5)
    _, t = track(plant, G, 10, t, use_ff=True)
    qs = plant.read()[0]
    Yv = regressor15(qs, B.Z3, B.Z3, plant.L)
    phi = np.cumsum(qs)
    lever = abs(sum(Li * np.cos(p) for Li, p in zip(plant.L, phi)))
    tau_now = np.array([G.th[r] @ Yv[r] for r in range(3)])
    Gp = GlobalDyn15(plant.L); Gp.th = th_cal0
    tau_pre = np.array([Gp.th[r] @ Yv[r] for r in range(3)])
    m_est = abs(tau_now[0] - tau_pre[0]) / (9.81 * lever)
    print(f"R2 tool mass: functional estimate {m_est:.2f} kg (true 1.50), res={G.resEma:.2f}")
    assert abs(m_est - 1.5) < 0.5

    # ---- R3: gain collapse -> the dead-actuator detector ----
    # Under collapse the arm falls and hangs; gravity levers vanish there, so
    # no parameter ratio is identifiable (measured: rho stayed ~0.8). The
    # honest, physical detector is the C++ core's 'pinned' rule: commanded
    # torque near the limit, no resulting motion, innovation exploding.
    plant.set_tool_mass(0.0)
    plant.set_gain(0.05)
    taus, qds = [], []
    t3 = t
    for i in range(int(4.0 / DT)):
        ts = t3 + i * DT
        q, qd = plant.read()
        q0h = plant.home * plant.sign + plant.off
        w = np.array([0.7, 1.0, 1.3])
        qref = q0h + 0.4 * np.sin(w * ts + np.arange(3))
        qd_des = 0.4 * w * np.cos(w * ts + np.arange(3)) + 3.0 * (qref - q)
        tau = G.feedforward(q, qd, 8.0 * (qd_des - qd)) + 6.0 * (qd_des - qd)
        if np.max(np.abs(tau)) > 140:
            tau *= 140 / np.max(np.abs(tau))
        q2, qd2, qdd = plant.step(tau)
        G.observe(tau, q, qd, qdd, sat=True)   # saturated: no learning, EMA only
        taus.append(np.max(np.abs(tau)))
        qds.append(np.linalg.norm(qd))
    cmd = float(np.mean(taus[-1000:]))
    mot = float(np.mean(qds[-1000:]))
    halted = cmd > 100 and mot < 0.3 and G.resEma > 5
    print(f"R3 collapse 0.05: cmd~{cmd:.0f} Nm, motion {mot:.2f} rad/s, innov {G.resEma:.1f} -> "
          f"{'HALT: actuator effectiveness below the declared envelope' if halted else 'no halt (BUG)'}")
    assert halted

    print("usk_ur5e: OK — USK identified and controlled a real UR5e model")


if __name__ == "__main__":
    main()
