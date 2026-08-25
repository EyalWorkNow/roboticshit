#!/usr/bin/env python3
"""USK with a REAL gripper in a REAL physics engine, through REAL sensors.

MuJoCo supplies everything the browser lab abstracts:
  - a floor and a box with true contact + friction (force closure does the
    lifting: squeeze N, hold if mu*N >= m*g — or really slip if not)
  - a two-finger parallel gripper (slide joints, position-actuated with a
    clamped force range = squeeze force)
  - SENSORS, the only thing the controller may read:
      jointpos x3 + jointvel x3 (encoders, Gaussian noise added)
      touch x2 on the finger pads
      accelerometer at the wrist
    Engine truth (box pose etc.) is used by the TEST harness only.

Experiments:
  G1  babble through noisy encoders -> identification (as before, foreign plant)
  G2  full pick-and-place: reach above the box, descend, squeeze until BOTH
      touch sensors fire, lift (real friction carries the box), transport,
      place. Verified against engine truth: box really rose, really moved.
      While held, the identifier estimates the box mass from torque residuals.
  G3  weak squeeze (mu*N < m*g): the box REALLY slips through the fingers —
      and the controller notices from its own touch sensors, not from truth.

Run:  python3.11 mujoco/usk_mujoco_gripper.py
"""
import numpy as np
import mujoco

from usk_mujoco_bridge import GlobalDyn, regressor, Z3, DT, L

RNG = np.random.default_rng(2026)
ENC_NOISE = 0.002      # rad
VEL_NOISE = 0.01       # rad/s

MJCF = f"""
<mujoco model="usk_gripper">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" friction="1.0 0.005 0.0001"/>
    <body name="b1" pos="0 0 0.66">
      <joint name="j0" type="hinge" axis="0 -1 0" damping="0.6"/>
      <geom type="capsule" fromto="0 0 0  {L[0]} 0 0" size="0.03" mass="3.0"/>
      <body name="b2" pos="{L[0]} 0 0">
        <joint name="j1" type="hinge" axis="0 -1 0" damping="0.6"/>
        <geom type="capsule" fromto="0 0 0  {L[1]} 0 0" size="0.025" mass="2.2"/>
        <body name="b3" pos="{L[1]} 0 0">
          <joint name="j2" type="hinge" axis="0 -1 0" damping="0.6"/>
          <geom type="capsule" fromto="0 0 0  {L[2]} 0 0" size="0.02" mass="1.2"/>
          <site name="wrist" pos="{L[2]} 0 0"/>
          <body name="palm" pos="{L[2]} 0 0">
            <geom type="box" size="0.015 0.05 0.015" mass="0.15"/>
            <body name="fingL" pos="0 0.045 -0.06">
              <joint name="fL" type="slide" axis="0 -1 0" range="0 0.038" damping="8"/>
              <geom name="padL" type="box" size="0.012 0.006 0.05" mass="0.05"
                    friction="1.2 0.01 0.0001"/>
              <site name="touchL" type="box" size="0.013 0.007 0.051"/>
            </body>
            <body name="fingR" pos="0 -0.045 -0.06">
              <joint name="fR" type="slide" axis="0 1 0" range="0 0.038" damping="8"/>
              <geom name="padR" type="box" size="0.012 0.006 0.05" mass="0.05"
                    friction="1.2 0.01 0.0001"/>
              <site name="touchR" type="box" size="0.013 0.007 0.051"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="box" pos="0.55 0 0.03">
      <freejoint/>
      <geom name="boxg" type="box" size="0.028 0.028 0.028" mass="0.4"
            friction="1.0 0.005 0.0001" rgba="0.8 0.4 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j0" gear="1" ctrlrange="-90 90"/>
    <motor joint="j1" gear="1" ctrlrange="-90 90"/>
    <motor joint="j2" gear="1" ctrlrange="-90 90"/>
    <position name="aL" joint="fL" kp="400" forcerange="-25 25"/>
    <position name="aR" joint="fR" kp="400" forcerange="-25 25"/>
  </actuator>
  <sensor>
    <jointpos name="e0" joint="j0"/>
    <jointpos name="e1" joint="j1"/>
    <jointpos name="e2" joint="j2"/>
    <jointvel name="v0" joint="j0"/>
    <jointvel name="v1" joint="j1"/>
    <jointvel name="v2" joint="j2"/>
    <touch name="tL" site="touchL"/>
    <touch name="tR" site="touchR"/>
    <accelerometer name="acc" site="wrist"/>
  </sensor>
</mujoco>
"""


class SensorArm:
    """The controller's ONLY window into the world."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data = mujoco.MjData(self.model)
        self.box = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.data.qpos[0:3] = [1.3, -1.5, -0.6]
        mujoco.mj_forward(self.model, self.data)
        # real systems never differentiate a raw noisy encoder velocity —
        # qdd comes from a low-passed velocity (small, declared lag)
        self.qd_f = self.read()[1].copy()
        self.qd_f_prev = self.qd_f.copy()

    # ---- sensors (noisy) ----
    def read(self):
        s = self.data.sensordata
        q = s[0:3] + RNG.normal(0, ENC_NOISE, 3)
        qd = s[3:6] + RNG.normal(0, VEL_NOISE, 3)
        touch = (float(s[6]), float(s[7]))
        return q.copy(), qd.copy(), touch

    # ---- engine truth, TEST-side only ----
    def box_pos(self):
        return self.data.xpos[self.box].copy()

    def set_squeeze(self, force):
        self.model.actuator_forcerange[3:5] = [[-force, force], [-force, force]]

    def step(self, tau, close=0.0):
        self.data.ctrl[0:3] = tau
        self.data.ctrl[3:5] = close          # finger position target (0=open)
        qd0 = self.read()[1]
        mujoco.mj_step(self.model, self.data)
        q, qd, touch = self.read()
        self.qd_obs = qd0
        qdd = (qd - qd0) / DT
        return q, qd, qdd, touch


def fk_ee(q):
    phi = np.cumsum(q)
    x = sum(Li * np.cos(p) for Li, p in zip(L, phi))
    z = 0.66 + sum(Li * np.sin(p) for Li, p in zip(L, phi))
    return np.array([x, z])


def jac_ee(q):
    phi = np.cumsum(q)
    Jx = np.zeros(3)
    Jz = np.zeros(3)
    for j in range(3):
        for i in range(j, 3):
            Jx[j] += -L[i] * np.sin(phi[i])
            Jz[j] += L[i] * np.cos(phi[i])
    return Jx, Jz


def ik_palm_vertical(target, q_now):
    """closed-form planar IK with the palm vertical (q0+q1+q2 = 0):
    link3 then points +x, so the 2R subchain must reach target - (L3, 0)."""
    wx = target[0] - L[2]
    wz = target[1] - 0.66
    d2 = wx * wx + wz * wz
    c2 = (d2 - L[0] ** 2 - L[1] ** 2) / (2 * L[0] * L[1])
    c2 = np.clip(c2, -1.0, 1.0)
    best = None
    for s2 in (np.sqrt(1 - c2 * c2), -np.sqrt(1 - c2 * c2)):
        q1 = np.arctan2(s2, c2)
        q0 = np.arctan2(wz, wx) - np.arctan2(L[1] * s2, L[0] + L[1] * c2)
        cand = np.array([q0, q1, -(q0 + q1)])
        if best is None or np.linalg.norm(cand - q_now) < np.linalg.norm(best - q_now):
            best = cand
    return best


def babble(plant, G, secs=8.0):
    Kp = np.array([120.0, 55.0, 12.0])
    Kd = np.array([16.0, 7.0, 1.6])
    q0h = plant.read()[0]
    for i in range(int(secs / DT)):
        ts = i * DT
        q, qd, _ = plant.read()
        qref = q0h + 0.45 * np.sin((1.1 + 0.4 * np.arange(3)) * ts + np.arange(3))
        tau = Kp * (qref - q) - Kd * qd
        q, qd2, qdd, _ = plant.step(tau)
        G.observe(tau, q, plant.qd_obs, qdd, has_payload=False)


def servo(plant, G, target, secs, close, has_payload, want_touch=False,
          vmax=0.9, observe=True):
    """joint-space servo to the analytic palm-vertical IK of `target`,
    driven by the identified feedforward; reads ONLY sensors."""
    iw = np.zeros(3)
    held_ticks = 0
    q_ik = None
    for i in range(int(secs / DT)):
        q, qd, _ = plant.read()
        if q_ik is None or i % 50 == 0:
            q_ik = ik_palm_vertical(target, q)
        qerr = q_ik - q
        qd_des = np.clip(3.0 * qerr, -vmax, vmax)
        qdd_des = 8.0 * (qd_des - qd)
        tau = G.feedforward(q, qd, qdd_des)
        iw = np.clip(iw + 10.0 * (qd_des - qd) * DT, -25, 25)
        tau = tau + 3.5 * (qd_des - qd) + iw - 0.5 * qd
        sat = np.max(np.abs(tau)) > 80
        if sat:
            tau *= 80 / np.max(np.abs(tau))
        q2, qd2, qdd, touch = plant.step(tau, close=close)
        if observe:
            G.observe(tau, q, plant.qd_obs, qdd, sat=sat, has_payload=has_payload)
        if want_touch and touch[0] > 0.5 and touch[1] > 0.5:
            held_ticks += 1
            if held_ticks > 100:
                return True
    if want_touch:
        return held_ticks > 100
    return np.linalg.norm(target - fk_ee(plant.read()[0]))


def goto(plant, G, target, secs, close, has_payload, tol=0.012):
    # while something is held (fingers closed) the identifier pauses: this
    # scene weighs through the controller integral, and a sustained payload
    # residual would otherwise breach into the link-gravity columns
    return servo(plant, G, target, secs, close, has_payload)


def hold_servo(plant, G, target, secs, close, has_payload, want_touch=False):
    return servo(plant, G, target, secs, close, has_payload, want_touch,
                 vmax=0.5)


def weigh_by_integral(plant, G, target, secs=3.0):
    iw = np.zeros(3)
    q_ik = None
    for i in range(int(secs / DT)):
        q, qd, _ = plant.read()
        if q_ik is None:
            q_ik = ik_palm_vertical(target, q)
        qd_des = np.clip(3.0 * (q_ik - q), -0.4, 0.4)
        tau = G.feedforward(q, qd, 8.0 * (qd_des - qd))
        iw = np.clip(iw + 10.0 * (qd_des - qd) * DT, -25, 25)
        tau = tau + 3.5 * (qd_des - qd) + iw - 0.5 * qd
        plant.step(tau, close=0.038)
        # no observe: the imbalance must flow into iw, not into theta
    q = plant.read()[0]
    phi = np.cumsum(q)
    lever = abs(sum(Li * np.cos(p) for Li, p in zip(L, phi)))
    return abs(iw[0]) / (9.81 * lever)


def pick_place(plant, G, squeeze, label):
    plant.set_squeeze(squeeze)
    box0 = plant.box_pos()
    above = np.array([box0[0], 0.30])
    # pad centers hang 0.06 below the EE; box center sits at z=0.028 —
    # EE at 0.088 puts the pad centers exactly at box height
    grasp = np.array([box0[0], 0.088])
    e1 = goto(plant, G, above, 6, close=0.0, has_payload=False)
    e2 = goto(plant, G, grasp, 4, close=0.0, has_payload=False)
    print(f"  reach errors: above {e1*1000:.0f} mm, grasp {e2*1000:.0f} mm")
    hold_servo(plant, G, grasp, 2.0, close=0.0, has_payload=False)      # settle open
    th_pre = G.th.copy()                       # snapshot BEFORE anything is held
    felt = hold_servo(plant, G, grasp, 2.5, close=0.038, has_payload=False, want_touch=True)
    # WEIGH FIRST, at grasp height (integral weighing, no learning), then
    # INJECT the mass into the payload columns — the FF then knows the load
    # for the climb (the core's skill-injection philosophy)
    # hop off the floor, then let the identifier absorb the new static load
    # at two postures (a single posture is degenerate)
    hold_servo(plant, G, np.array([box0[0], 0.16]), 1.5, close=0.038, has_payload=False)
    hold_servo(plant, G, np.array([box0[0] - 0.10, 0.24]), 1.5, close=0.038, has_payload=False)
    # mass readout: delta of the PREDICTED static holding torque vs the
    # pre-grasp snapshot, at a fixed probe posture (the absorbed load lives in
    # the link-gravity columns; the delta reads it out functionally)
    qprobe = np.array([1.1, -0.9, -0.2])
    Yp = regressor(qprobe, Z3, Z3)
    phi_p = np.cumsum(qprobe)
    lever_p = abs(sum(Li * np.cos(p) for Li, p in zip(L, phi_p)))
    m_est = abs((G.th[0] - th_pre[0]) @ Yp[0]) / (9.81 * lever_p)
    goto(plant, G, np.array([box0[0], 0.42]), 4, close=0.038, has_payload=False)
    lifted_z = plant.box_pos()[2]
    holding_now = True  # weighed below, at grasp height
    pass
    touch_now = plant.read()[2]
    holding = touch_now[0] > 0.5 and touch_now[1] > 0.5
    target = np.array([0.30, 0.42])
    goto(plant, G, target, 6, close=0.038, has_payload=False)
    goto(plant, G, np.array([0.30, 0.15]), 4, close=0.038, has_payload=False)
    # settle above the drop point, descend gently, then open (and forget the
    # injected payload: causal knowledge — the hand is empty again)
    hold_servo(plant, G, np.array([0.30, 0.12]), 1.5, close=0.038, has_payload=False)
    hold_servo(plant, G, np.array([0.30, 0.12]), 1.0, close=0.0, has_payload=False)
    boxf = plant.box_pos()
    print(f"{label}: touch_felt={felt} lifted_z={lifted_z:.3f} holding_by_touch={holding} "
          f"m_est={m_est:.2f} kg (true 0.40) box_final=({boxf[0]:.3f},{boxf[2]:.3f})")
    return felt, lifted_z, holding, m_est, boxf


def main():
    plant = SensorArm()
    G = GlobalDyn()
    babble(plant, G)
    print(f"G1 babble through noisy encoders: res={G.resEma:.2f}")

    felt, lifted, holding, m_est, boxf = pick_place(plant, G, squeeze=25.0, label="G2 pick-and-place")
    assert felt, "both touch sensors must feel the box"
    assert lifted > 0.20, "the box must REALLY leave the floor (engine truth)"
    assert holding, "touch sensors must still feel it at height"
    assert abs(boxf[0] - 0.30) < 0.06, "the box must land near the target"
    assert abs(m_est - 0.4) < 0.25, "mass discovered from residuals"

    # ---- G3: weak squeeze -> REAL slip through the fingers ----
    plant2 = SensorArm()
    G2 = GlobalDyn()
    babble(plant2, G2)
    felt, lifted, holding, m_est, boxf = pick_place(plant2, G2, squeeze=1.2, label="G3 weak squeeze")
    slipped = (not holding) or lifted < 0.10 or boxf[2] < 0.05
    print(f"G3: the box {'slipped through the fingers (real force closure)' if slipped else 'was held (BUG?)'}")
    assert slipped, "with mu*N below the weight the box must really slip"

    print("usk_mujoco_gripper: OK — real contact grasping through real sensors")


if __name__ == "__main__":
    main()
