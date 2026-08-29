#!/usr/bin/env python3
"""REAL-WORLD SENSING for one-shot manipulation: latency + proprioception.

Two sim-to-real gaps closed at the software layer, so the same code runs
on hardware unchanged:

  ASYNCHRONOUS, LATENT VISION — in the real world the camera is 30 Hz
      with 50-150 ms of pipeline delay, not a synchronous oracle. Here
      every frame carries its CAPTURE TIMESTAMP, is delivered only after a
      jittered latency, and the tracker leads the estimate by the
      observation's AGE. Acting on a stale fix as if it were fresh is the
      classic hardware failure.

  PROPRIOCEPTIVE GRASP COURT — the engine's contact forces are an oracle
      no robot has. What real grippers have: finger ENCODERS and motor
      EFFORT. The court becomes: fingers stalled at a gap above the
      earned empty-close gap => something is between them. Weighing uses
      the arm's own joint efforts against an EARNED empty-hand baseline.

Gates:
  R1 LATENT TRACKING   platform gliding 6.4 cm/s, camera 30 Hz with
                       250+-30 ms latency: age-led tracking lands the cube
                       (<= 6 cm). The naive tracker (age ignored) is run
                       and REPORTED alongside.
  R2 PROPRIO COURT     8 random-physics picks judged ONLY by finger
                       encoders + gripper effort (no engine contacts):
                       >= 7/8; a forced mid-carry drop is detected within
                       0.2 s by the same court.
  R3 SELF-WEIGHING     80 g vs 350 g payloads estimated from joint efforts
                       vs the earned empty baseline (within +-40%), and
                       the transport acceleration budget adapts to mass.

Run:  python3.11 mujoco/usk_realtime_panda.py
"""
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import usk_oneshot_panda as O                                  # noqa: E402
import usk_invariance_panda as IV                              # noqa: E402


class RealPanda(IV.PhysPanda):
    """PhysPanda + latent camera + proprioceptive-only grasp sensing."""

    def __init__(self):
        super().__init__()
        self.cam_latency = 0.0            # seconds; 0 = oracle mode
        self.cam_period = 1.0 / 30.0
        self._frames = []                 # (t_capture, kind, obs) queue
        self._last_shot = -1e9
        self.lat_rng = np.random.default_rng(4242)
        self.gap_empty = None
        self.tau_empty = None             # earned empty-hand effort baseline

    # ---- finger ENCODER gap (what a real gripper reports) ----
    def enc_gap(self):
        return float(self.data.qpos[7] + self.data.qpos[8])

    def grip_effort(self):
        return float(abs(self.data.actuator_force[7]))

    # ---- proprioceptive grasp court: encoders + effort, nothing else ----
    def grasped_sized(self, side):
        if self.gap_empty is None:
            return super().grasped_sized(side)      # not yet calibrated
        g = self.enc_gap()
        return self.gap_empty + 0.004 < g < 0.078 and self.grip_effort() > 0.5


    def _capture_tau(self, grip):
        """Deterministic effort capture at the weigh posture: arrive, FREEZE
        ctrl at the measured qpos, let the arm settle into the equilibrium
        that is a pure function of posture, then average. Two visits that
        merely 'settled' read 153 g apart empty-handed — at kp 4500 a
        milliradian of integrator history is 4.5 Nm (gate-caught)."""
        self.servo_to(np.array([0.45, 0.0, 0.24]), 0.0, grip, 0.008, 2.5)
        # the weigh posture is a SAVED JOINT VECTOR: two visits that stop
        # 8 mm apart in task space sit at different gravity torques and
        # read a 133 g phantom (gate-caught) — both visits command the
        # exact same qpos, so posture cancels out of the difference
        if not hasattr(self, "q_weigh"):
            self.q_weigh = self.data.qpos[:7].copy()
        self.data.ctrl[:7] = self.q_weigh
        self.data.ctrl[7] = grip
        for _ in range(int(0.5 / O.DT)):
            mujoco.mj_step(self.model, self.data)
        acc = np.zeros(7)
        n = int(0.3 / O.DT)
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            acc += self.data.actuator_force[:7]
        self._ctrl_lead = None
        return acc / n

    def calibrate_proprio(self):
        """Earn the empty-hand constants: the empty-close gap, and the
        joint-effort baseline at the standard carry posture."""
        q_save = self.data.qpos[:9].copy()
        # empty close in free air
        self.servo(np.array([0.30, 0.30, 0.35]), 0.0, 255, 0.8, gain=6.0)
        self.servo(np.array([0.30, 0.30, 0.35]), 0.0, 0, 0.6, gain=6.0)
        self.gap_empty = self.enc_gap()
        self.servo(np.array([0.30, 0.30, 0.35]), 0.0, 255, 0.4, gain=6.0)
        # effort baseline: same deterministic ritual as weigh(), closed grip
        self.tau_empty = self._capture_tau(0)
        self.data.qpos[:9] = q_save
        self.data.ctrl[:7] = q_save[:7]
        mujoco.mj_forward(self.model, self.data)

    def weigh(self):
        """Payload mass from joint efforts vs the earned empty baseline:
        d_tau = J^T (0,0,-m g)  =>  least-squares m."""
        d_tau = self._capture_tau(0) - self.tau_empty
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jacp, jacr, self.grip_point(),
                      self.hand)
        # the servo effort OPPOSES the payload's weight: d_tau = +J^T m g z
        a = jacp[2, :7] * abs(self.model.opt.gravity[2])
        m = float(a @ d_tau / max(a @ a, 1e-9))
        return max(m, 0.0)

    # ---- the latent camera: frames age before they arrive ----
    def pump_camera(self):
        """Called every tick: capture at 30 Hz, deliver after latency."""
        t = self.data.time
        if t - self._last_shot >= self.cam_period:
            self._last_shot = t
            obs = None
            if not self.blackout:
                rgb, depth = self._shoot()
                mask = (rgb[:, :, 2] -
                        np.maximum(rgb[:, :, 0], rgb[:, :, 1])) > 40
                area = int(mask.sum())
                # PARTIAL VIEW = UNTRUSTED CENTROID: occlusion by the
                # approaching arm doesn't jump the centroid, it CREEPS it
                # forward smoothly (47 mm bias measured) — no innovation
                # gate catches a smooth lie. The earned full-view area
                # tells us when we're seeing the whole object.
                self._area_full = max(getattr(self, "_area_full", 0), area)
                if area >= 0.8 * self._area_full and area > 12:
                    pz = self._mask_pose(mask, depth)
                    if pz is not None:
                        xy = np.array([pz[0], pz[1], 1.0]) @ self.A
                        obs = np.array([xy[0], xy[1],
                                        self.yaw_sign * pz[3]])
                        # velocity-grade frames must be ~pristine: a 90%%
                        # view biases the centroid a few mm, and the lead
                        # multiplies a 5 mm/s velocity error by the whole
                        # coast — 65 mm SIDEWAYS miss (gate-caught)
                        self._vgrade = area >= 0.95 * self._area_full
            if obs is not None:
                lat = self.cam_latency + 0.03 * (2 * self.lat_rng.random() - 1)
                self._frames.append((t, t + max(lat, 0.0),
                                     (obs, self._vgrade)))
        out = None
        while self._frames and self._frames[0][1] <= t:
            cap, _, pack = self._frames.pop(0)
            out = (cap, pack[0], pack[1])
        return out                # newest delivered (t, obs, vgrade) or None


def latent_track_place(P, prog, side, gyaw, compensate=True):
    """Transport + release onto a moving platform using ONLY latent frames.
    Returns final xy error. compensate=False acts on stale fixes as fresh."""
    dof = P.model.body_dofadr[P.plat]
    est = {"p": None, "v": np.zeros(2), "t": 0.0}

    def tick(_i):
        P.data.qvel[dof] = 0.045
        P.data.qvel[dof + 1] = 0.045
        P.data.qvel[dof + 2:dof + 6] = 0
        fr = P.pump_camera()
        if fr is not None:
            cap, obs, vgrade = fr
            # innovation gate (same lesson as the live tracker): occlusion
            # artifacts jump the centroid; a platform cannot. Without it
            # the velocity estimate was built FROM the artifacts and the
            # age-led fix swung +-10 cm — worse than naive (gate-caught).
            if est["p"] is not None:
                since = cap - est.get("acc_t", -1.0)
                radius = 0.03 + 0.06 * max(since, 0.0)
                if np.linalg.norm(obs[:2] - est["p"][:2]) > radius:
                    fr = None
                else:
                    est["acc_t"] = cap
            if fr is not None:
                if est["p"] is not None and cap > est["t"] and vgrade \
                        and est.get("vgrade_prev"):
                    dt = cap - est["t"]
                    if dt > 1e-3:
                        v_new = (obs[:2] - est["p"][:2]) / dt
                        if np.linalg.norm(v_new) < 0.15:
                            est["v"] = 0.7 * est["v"] + 0.3 * v_new
                est["p"], est["t"] = obs.copy(), cap
                est["vgrade_prev"] = vgrade

    def plat_now(horizon=0.12):
        p = est["p"].copy()
        if compensate:
            # cap the coast at 1.2 s: v is earned from FULL-VIEW frames
            # only, so extrapolating through the endgame occlusion (when
            # the descending arm hides the target) is what the lead is FOR
            age = min(P.data.time - est["t"], 1.2) + horizon
            p[:2] = p[:2] + est["v"] * age
        return p

    # sight the platform (wait until a frame arrives)
    for _ in range(int(1.0 / O.DT)):
        mujoco.mj_step(P.model, P.data)
        tick(0)
        if est["p"] is not None:
            break
    assert est["p"] is not None, "no frame ever delivered"

    def live(z, horizon=0.12):
        def f(_t):
            rxy, _ = O.OneShotProgram.from_frame(plat_now(horizon),
                                                 prog.release_off)
            return np.array([rxy[0], rxy[1], z])
        return f

    P.servo_to(live(0.24), gyaw, 0, 0.015, 2.6, extra_cb=lambda i: tick(i) or False)
    rel_z = max(prog.release_z * (side / 0.044), 0.07 + side / 2)
    # descend+release aim with a DROP horizon: between the open command and
    # touchdown the target advances another release-flight's worth
    P.servo_to(live(rel_z, 0.30), gyaw, 0, 0.008, 2.0,
               extra_cb=lambda i: tick(i) or False)
    rxy, _ = O.OneShotProgram.from_frame(plat_now(0.35), prog.release_off)
    P.servo(np.array([rxy[0], rxy[1], rel_z]), gyaw, 255, 0.3)
    P.servo_to(np.array([rxy[0], rxy[1], 0.28]), gyaw, 255, 0.02, 0.8)
    for _ in range(int(0.35 / O.DT)):
        P.data.qvel[dof:dof + 2] = 0.045
        mujoco.mj_step(P.model, P.data)
    return float(np.linalg.norm(P.truth_xy(P.cube) - P.truth_xy(P.plat)))


def pick(P, prog):
    """Vision pick (oracle-instant camera is fine for the PICK — the object
    is static; the latency gates target the MOVING target phase)."""
    P.servo_to(np.array([0.30, 0.38, 0.45]), 0.0, 255, 0.03, 1.0)
    cube, side = P.see_cube_sized()
    if cube is None:
        return None, None, None
    gxy, gyaw = O.OneShotProgram.from_frame(cube, prog.grasp_off)
    gz = max(0.020, side * 1.14 - 0.042)
    P.servo_to(np.array([gxy[0], gxy[1], 0.20]), gyaw, 255, 0.012, 2.0)
    P.servo_to(np.array([gxy[0], gxy[1], gz]), gyaw, 255, 0.004, 2.0)
    P.close_to(np.array([gxy[0], gxy[1], gz]), gyaw, side, 0.7)
    P.servo_to(np.array([gxy[0], gxy[1], 0.24]), gyaw, 0, 0.012, 1.6)
    if not P.grasped_sized(side):
        return None, side, gyaw
    return np.array([gxy[0], gxy[1]]), side, gyaw


def main():
    P = RealPanda()
    P.self_calibrate()
    P.set_physics()
    P.reset_phys((0.55, 0.10, 0.0), (0.45, -0.30, 0.0), seed=0)
    P.calibrate_proprio()
    print(f"earned proprio constants: empty-close gap {P.gap_empty*1000:.1f} mm, "
          f"effort baseline |tau| {np.linalg.norm(P.tau_empty):.1f} Nm")
    prog = O.demonstrate(P)

    # ---------------- R1: latent 30 Hz camera on a moving target ----------------
    errs = {}
    for comp in (True, False):
        P.set_physics()
        P.reset_phys((0.55, 0.18, 0.2), (0.30, -0.32, 0.0), seed=7)
        P.cam_latency = 0.25
        P._frames.clear()
        P._last_shot = -1e9
        g, side, gyaw = pick(P, prog)
        assert g is not None, "R1 pick failed"
        errs[comp] = latent_track_place(P, prog, side, gyaw, compensate=comp)
        P.cam_latency = 0.0
    print(f"R1 latent camera (30 Hz, 250±30 ms, 6.4 cm/s): age-led {errs[True]*1000:.0f} mm"
          f" | naive (age ignored) {errs[False]*1000:.0f} mm")
    r1 = errs[True] < 0.06

    # ---------------- R2: proprioceptive court on a mini-panel ----------------
    rng = np.random.default_rng(55)
    wins = 0
    for t in range(8):
        gph = 3.0 + 17.0 * rng.random()
        mass = 0.02 + 0.38 * rng.random()
        half = 0.015 + 0.0105 * rng.random()
        fric = 0.4 + 0.8 * rng.random()
        ca = (0.34 + 0.28 * rng.random(), -0.05 + 0.32 * rng.random(),
              -1 + 2 * rng.random())
        pa = (0.34 + 0.28 * rng.random(), -0.34 + 0.12 * rng.random(),
              -1 + 2 * rng.random())
        P.set_physics(gph, mass, half, fric)
        P.reset_phys(ca, pa, seed=200 + t)
        ok, err, secs = IV.fast_pickplace(P, prog)
        wins += bool(ok)
        e = f"{err*1000:.0f} mm" if not isinstance(err, str) else err
        print(f"  R2 pick {t} (g={gph:.1f} m={mass*1000:.0f}g "
              f"s={2*half*1000:.0f}mm): {'OK' if ok else 'FAIL'} ({e})")
    print(f"R2 proprio-court mini-panel: {wins}/8")

    # forced drop: teleport the cube out of the fingers mid-carry
    P.set_physics()
    P.reset_phys((0.52, 0.20, 0.0), (0.42, -0.26, 0.0), seed=300)
    g, side, gyaw = pick(P, prog)
    assert g is not None
    t_drop, detected_after = None, None
    for i in range(int(1.5 / O.DT)):
        P.servo(np.array([0.42, -0.26, 0.24]), gyaw, 0, O.DT * 2, gain=6.0)
        if i == 200:
            t_drop = P.data.time
            qa = P.cube_qs[0]
            P.place_obj(qa, (1.2, 1.2, 0.0), 0.026)     # yanked away
            mujoco.mj_forward(P.model, P.data)
        if t_drop is not None and not P.grasped_sized(side):
            detected_after = P.data.time - t_drop
            break
    print(f"R2 forced drop detected after {detected_after*1000:.0f} ms "
          f"(encoders+effort only)")
    r2 = wins >= 7 and detected_after is not None and detected_after < 0.2

    # ---------------- R3: self-weighing + adaptive accel budget ----------------
    m_est = {}
    for mass in (0.08, 0.35):
        P.set_physics(mass=mass)
        P.reset_phys((0.52, 0.20, 0.0), (0.42, -0.26, 0.0), seed=400)
        g, side, gyaw = pick(P, prog)
        assert g is not None, f"R3 pick failed at {mass}"
        m_est[mass] = P.weigh()
        print(f"  R3 weigh: true {mass*1000:.0f} g -> measured "
              f"{m_est[mass]*1000:.0f} g")
    ok_w = all(abs(m_est[m] - m) / m < 0.40 for m in m_est)
    vmax_light = 1.0 / (1.0 + 2.0 * m_est[0.08])
    vmax_heavy = 1.0 / (1.0 + 2.0 * m_est[0.35])
    print(f"R3 adaptive speed budget: light {vmax_light:.2f} / heavy "
          f"{vmax_heavy:.2f} m/s (earned from the weigh, not declared)")
    r3 = ok_w and vmax_heavy < vmax_light

    assert r1 and r2 and r3
    print("usk_realtime_panda: OK — latency-led vision, proprioceptive court, "
          "self-weighing")


if __name__ == "__main__":
    main()
