#!/usr/bin/env python3
"""USK vs an INDEPENDENT physics engine (MuJoCo).

The honest external-validity test: the plant is MuJoCo's own rigid-body
engine (contacts, integrator, inertia model — none of it ours); the
controller/identifier is a faithful Python port of the USK torque-space
GlobalDyn (include/usk/arm3d.h). Nothing is fitted to the engine: the
regressor comes from OUR analytic model class, and the residuals honestly
show whatever MuJoCo's plant does that our class cannot express.

Experiments (deterministic, headless):
  M1  one babble episode -> feedforward tracking vs PD-only baseline
  M2  a 2.0 kg ball WELDED to the EE at runtime -> functional mass estimate
  M3  actuator gain cut to 0.75 (in-envelope)  -> recovery, no halt
  M4  actuator gain cut to 0.05 (collapse)     -> identified-gain halt (rho)

Run:  python3.11 mujoco/usk_mujoco_bridge.py
"""
import numpy as np
import mujoco

DT = 0.002
L = [0.42, 0.36, 0.25]          # OUR declared link lengths (model class)
NP = 13                          # regressor columns, as in arm3d.h

MJCF = f"""
<mujoco model="usk3r">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="b1" pos="0 0 1.0">
      <joint name="j0" type="hinge" axis="0 -1 0" damping="0.6"/>
      <geom type="capsule" fromto="0 0 0  {L[0]} 0 0" size="0.03" mass="3.0"/>
      <body name="b2" pos="{L[0]} 0 0">
        <joint name="j1" type="hinge" axis="0 -1 0" damping="0.6"/>
        <geom type="capsule" fromto="0 0 0  {L[1]} 0 0" size="0.025" mass="2.2"/>
        <body name="b3" pos="{L[1]} 0 0">
          <joint name="j2" type="hinge" axis="0 -1 0" damping="0.6"/>
          <geom type="capsule" fromto="0 0 0  {L[2]} 0 0" size="0.02" mass="1.2"/>
          <site name="ee" pos="{L[2]} 0 0"/>
          <body name="ballb" pos="{L[2]} 0 -0.05">
            <geom name="ball" type="sphere" size="0.04" mass="2.0"
                  contype="0" conaffinity="0"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j0" gear="1" ctrlrange="-90 90"/>
    <motor joint="j1" gear="1" ctrlrange="-90 90"/>
    <motor joint="j2" gear="1" ctrlrange="-90 90"/>
  </actuator>
</mujoco>
"""
# NOTE the payload ball: rigidly attached to link 3 but with mass toggled at
# runtime via model.body_mass — the ENGINE then carries it; we never tell the
# identifier, which must discover it from torque residuals alone.


# ---------------- faithful port of PlanarArm::rne (arm.h) ----------------
def rne(q, qd, qdd, m, payload, fld, Ls=L):
    n = 3
    phi = np.cumsum(q)
    p = np.zeros((n + 1, 2))
    for i in range(n):
        u = np.array([np.cos(phi[i]), np.sin(phi[i])])
        p[i + 1] = p[i] + Ls[i] * u
    w = al = 0.0
    a = np.zeros(2)
    v = np.zeros(2)
    ac = np.zeros((n, 2))
    c = np.zeros((n, 2))
    aee = np.zeros(2)
    for i in range(n):
        w += qd[i]; al += qdd[i]
        u = np.array([np.cos(phi[i]), np.sin(phi[i])])
        nn = np.array([-u[1], u[0]])
        r = 0.5 * Ls[i]
        c[i] = p[i] + r * u
        ac[i] = a + al * r * nn - w * w * r * u
        a = a + al * Ls[i] * nn - w * w * Ls[i] * u
        v = v + w * Ls[i] * nn
        if i == n - 1:
            aee = a.copy()
    F = np.zeros((n, 2))
    Nm = np.zeros(n)
    asum = 0.0
    for i in range(n):
        asum += qdd[i]
        I = m[i] * Ls[i] * Ls[i] / 12.0
        F[i] = m[i] * (ac[i] - fld(c[i]))
        Nm[i] = I * asum
    Fp = payload * (aee - fld(p[n])) if payload > 0 else np.zeros(2)
    tau = np.zeros(n)
    for j in range(n):
        t = 0.0
        for i in range(j, n):
            d = c[i] - p[j]
            t += d[0] * F[i][1] - d[1] * F[i][0] + Nm[i]
        if payload > 0:
            d = p[n] - p[j]
            t += d[0] * Fp[1] - d[1] * Fp[0]
        tau[j] = t
    return tau


G_Z = lambda _: np.zeros(2)
G_V = lambda _: np.array([0.0, -1.0])
G_H = lambda _: np.array([1.0, 0.0])
Z3 = np.zeros(3)


def regressor(q, qd, qdd):
    Y = np.zeros((3, NP))
    for pidx in range(4):
        m = [1.0 if i == pidx else 0.0 for i in range(3)]
        pay = 1.0 if pidx == 3 else 0.0
        if pidx == 3:
            m = [0.0, 0.0, 0.0]
        Y[:, 3 * pidx + 0] = rne(q, qd, qdd, m, pay, G_Z)
        Y[:, 3 * pidx + 1] = -rne(q, Z3, Z3, m, pay, G_V)
        Y[:, 3 * pidx + 2] = -rne(q, Z3, Z3, m, pay, G_H)
    Y[:, 12] = qd
    return Y


class GlobalDyn:
    """Port of usk::GlobalDyn: lambda=1 RLS, dead zone, selective resets."""

    def __init__(self):
        self.th = np.zeros((3, NP))
        self.P = np.stack([np.eye(NP) * 5.0 for _ in range(3)])
        self.resEma = 0.5
        self.cool = 0
        self.resets = 0

    def soft_reset(self):
        for r in range(3):
            self.P[r] = np.diag([5.0 if ((i % 3 != 0 and i < 12) or (9 <= i < 12))
                                 else 0.3 for i in range(NP)])
        self.resets += 1

    def payload_reset(self):
        for r in range(3):
            self.th[r, 9:12] = 0
            self.P[r][9:12, :] = 0
            self.P[r][:, 9:12] = 0
            self.P[r][9:12, 9:12] = np.eye(3) * 5.0

    def reopen(self):
        self.P = np.stack([np.eye(NP) * 5.0 for _ in range(3)])

    def observe(self, tau, q, qd, qdd, sat=False, exo=False, has_payload=True):
        if exo:
            return
        Y = regressor(q, qd, qdd)
        if not has_payload:
            Y[:, 9:12] = 0
        if self.cool > 0:
            self.cool -= 1
        worst = max(abs(tau[r] - self.th[r] @ Y[r]) for r in range(3))
        self.resEma = 0.995 * self.resEma + 0.005 * worst
        if sat:
            return
        if worst > max(4.0, 8.0 * self.resEma) and self.cool == 0:
            self.soft_reset()
            self.cool = 40
        for r in range(3):
            e = tau[r] - self.th[r] @ Y[r]
            if abs(e) < 0.2:
                continue
            Pf = self.P[r] @ Y[r]
            den = 1.0 + Y[r] @ Pf
            self.th[r] += Pf * e / den
            self.P[r] -= np.outer(Pf, Pf) / den

    def feedforward(self, q, qd, qdd):
        Y = regressor(q, qd, qdd)
        return np.array([self.th[r] @ Y[r] for r in range(3)])


# ---------------- the MuJoCo plant ----------------
class Plant:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data = mujoco.MjData(self.model)
        self.ball_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ballb")
        self.ball_mass0 = float(self.model.body_mass[self.ball_body])
        self.set_payload(0.0)
        self.data.qpos[:] = [1.4, -1.1, -0.5]
        mujoco.mj_forward(self.model, self.data)

    def set_payload(self, mass):
        self.model.body_mass[self.ball_body] = max(mass, 1e-9)
        self.model.body_inertia[self.ball_body] = np.maximum(
            self.model.body_inertia[self.ball_body]
            * (max(mass, 1e-9) / max(self.ball_mass0, 1e-9)), 1e-10)
        mujoco.mj_setConst(self.model, self.data)

    def set_gain(self, g):
        self.model.actuator_gainprm[:, 0] = g

    def step(self, tau):
        self.data.ctrl[:] = tau
        qd0 = self.data.qvel.copy()
        mujoco.mj_step(self.model, self.data)
        qdd = (self.data.qvel - qd0) / DT
        return self.data.qpos.copy(), self.data.qvel.copy(), qdd


def track(plant, G, secs, t0, use_ff, observe=True, has_payload=False):
    """sinusoid joint references; returns RMS tracking error."""
    errs = []
    iw = np.zeros(3)
    n = int(secs / DT)
    for i in range(n):
        ts = t0 + i * DT
        q, qdv = plant.data.qpos.copy(), plant.data.qvel.copy()
        qref = np.array([1.4, -1.1, -0.5]) + 0.5 * np.sin(
            np.array([0.7, 1.0, 1.3]) * ts + np.array([0, 1, 2]))
        qdref = 0.5 * np.array([0.7, 1.0, 1.3]) * np.cos(
            np.array([0.7, 1.0, 1.3]) * ts + np.array([0, 1, 2]))
        qd_des = qdref + 2.0 * (qref - q)
        qdd_des = 8.0 * (qd_des - qdv)
        tau = G.feedforward(q, qdv, qdd_des) if use_ff else np.zeros(3)
        iw = np.clip(iw + 12.0 * (qd_des - qdv) * DT, -30, 30)
        tau = tau + 2.0 * (qd_des - qdv) + iw
        sat = np.max(np.abs(tau)) > 80
        if sat:
            tau *= 80 / np.max(np.abs(tau))
        q2, qd2, qdd = plant.step(tau)
        if observe:
            G.observe(tau, q, qdv, qdd, sat=sat, has_payload=has_payload)
        errs.append(np.linalg.norm(qref - q))
    return float(np.sqrt(np.mean(np.square(errs)))), t0 + secs


def babble(plant, G, secs=8.0):
    Kp = np.array([120.0, 55.0, 12.0])
    Kd = np.array([16.0, 7.0, 1.6])
    q0h = plant.data.qpos.copy()
    for i in range(int(secs / DT)):
        ts = i * DT
        q, qdv = plant.data.qpos.copy(), plant.data.qvel.copy()
        qref = q0h + 0.55 * np.sin((1.1 + 0.4 * np.arange(3)) * ts + np.arange(3))
        tau = Kp * (qref - q) - Kd * qdv
        q2, qd2, qdd = plant.step(tau)
        G.observe(tau, q, qdv, qdd, has_payload=False)


def main():
    plant = Plant()
    G = GlobalDyn()

    # ---- M1: one babble -> feedforward beats PD-only in FOREIGN physics ----
    babble(plant, G)
    th_cal0 = G.th.copy()
    t = 8.0
    rms_pd, t = track(plant, G, 10, t, use_ff=False, observe=False)
    rms_ff, t = track(plant, G, 10, t, use_ff=True)
    print(f"M1 tracking RMS: PD-only {rms_pd:.3f} rad | +USK feedforward {rms_ff:.3f} rad "
          f"| improvement x{rms_pd / rms_ff:.1f}  res={G.resEma:.2f}")
    assert rms_ff < rms_pd / 2, "feedforward must at least halve the tracking error"

    # ---- M2: 2.0 kg welded at runtime -> discovered from residuals ----
    plant.set_payload(2.0)
    G.payload_reset()
    rms, t = track(plant, G, 8, t, use_ff=True, has_payload=True)
    # functional mass readout: static holding-torque delta at a probe posture
    qs = np.array([1.2, -0.9, -0.4])
    tau_now = G.feedforward(qs, Z3, Z3)
    G2 = GlobalDyn(); G2.th = th_cal0
    tau_pre = G2.feedforward(qs, Z3, Z3)
    phi = np.cumsum(qs)
    lever = abs(sum(Li * np.cos(p) for Li, p in zip(L, phi)))
    m_est = abs(tau_now[0] - tau_pre[0]) / (9.81 * lever)
    print(f"M2 payload: functional mass estimate {m_est:.2f} kg (true 2.00), res={G.resEma:.2f}")
    assert abs(m_est - 2.0) < 0.5

    # ---- M3: in-envelope gain cut -> recover, keep working ----
    plant.set_payload(0.0)
    G.payload_reset()
    plant.set_gain(0.75)
    _, t = track(plant, G, 8, t, use_ff=True)          # adaptation transient
    rms3, t = track(plant, G, 6, t, use_ff=True)       # steady-state after recovery
    print(f"M3 gain 0.75: recovered tracking RMS {rms3:.3f} rad, res={G.resEma:.2f}, "
          f"soft resets so far {G.resets}")
    assert rms3 < 0.25

    # ---- M4: collapse -> identified relative gain leaves the envelope ----
    plant.set_gain(0.05)
    G.reopen()                     # a practice-style burst re-identifies honestly
    babble(plant, G, 6.0)
    n0 = np.linalg.norm(th_cal0[:, [0, 3, 6]])
    n1 = np.linalg.norm(G.th[:, [0, 3, 6]])
    rho = n0 / max(n1, 1e-12)
    halted = rho < 0.15 or rho > 1.8
    print(f"M4 collapse 0.05: identified relative gain rho={rho:.3f} -> "
          f"{'HALT: outside the declared gain envelope' if halted else 'no halt (BUG)'}")
    assert halted

    print("usk_mujoco_bridge: OK — USK identified and controlled MuJoCo's plant")


if __name__ == "__main__":
    main()
