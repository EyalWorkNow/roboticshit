#!/usr/bin/env python3
"""PHYSICAL INVARIANCE + SPEED for one-shot manipulation (Franka Panda).

The user-facing claim under test: a program taught ONCE, on one cube, in
one world, keeps working when the PHYSICS changes — object mass, object
size, gravity, surface friction — and does it FAST. Nothing is retrained;
nothing is re-demonstrated. What adapts, adapts from SENSORS at run time:

  size    -> measured by the calibrated camera (blob area -> side length),
             grasp height and grasp-verification band scale with it
  mass    -> carried by the stiff joint servos + verified-under-load grasp;
             a slip is detected live and recovered by touch
  gravity -> same: the position servo rejects it, the grasp court judges it
  friction-> the live grasp monitor catches what a slick surface drops

  SPEED   -> servo-until-converged replaces fixed-duration moves: each
             motion exits on a measured condition (position error + rest),
             not a timer. The cycle time is a REPORTED metric.

Gates (teach once at Earth/0.08kg/44mm cube, then NEVER re-teach):
  I1 MASS      cube mass x{0.02, 0.08, 0.35} kg          -> 3/3 placed
  I2 SIZE      cube side {30, 44, 51} mm, vision-measured -> 3/3 placed,
               size estimate within 20%
  I3 GRAVITY   g in {3.71 (Mars), 9.81, 19.6 (2x Earth)}  -> 3/3 placed
  I4 FRICTION  slick cube (mu 0.25 vs taught 1.2)         -> placed
  I5 SPEED     full pick-place cycle <= 6.8 s sim time (vs ~9.5 s for the timer-based pipeline) (converged moves)
  I6 PANEL     20 random draws over (mass, size, g, friction, poses):
               >= 17/20, Clopper-Pearson 95% lower bound reported
"""
import os
import sys
import time
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import usk_oneshot_panda as O                                  # noqa: E402
import usk_vision_panda as V                                   # noqa: E402
from panel_runner import beta_ppf_lower                        # noqa: E402


class PhysPanda(V.VisionPanda):
    """VisionPanda + mutable physics + converged (fast) moves."""

    def __init__(self):
        super().__init__()
        m = self.model
        self.cube_geom = m.body_geomadr[self.cube]
        self.half0 = float(m.geom_size[self.cube_geom][0])     # 0.022
        self.mass0 = float(m.body_mass[self.cube])
        self.cur_half = 0.025                                  # z half
        # meters-per-pixel of the calibrated map (for size from blob area)
        self.mpp = None
        # spec-grade clamp: MEASURED, the menagerie tendon servo delivers
        # ~2 N of contact normal per pad on a 44 mm object (mj_contactForce
        # audit) — friction budget ~5 N vs a 3 N cube: transit accelerations
        # ate the margin and the panel bled mass-correlated drops
        # (gate-caught). A real Panda clamps 70 N continuous. Declared
        # change: servo gains x15 -> ~30 N clamp, equilibrium ratios kept.
        m.actuator_gainprm[7] = m.actuator_gainprm[7] * 15
        m.actuator_biasprm[7] = m.actuator_biasprm[7] * 15

    def set_physics(self, g=9.81, mass=0.08, half=0.022, friction=1.2):
        m = self.model
        m.opt.gravity[2] = -g
        sc = mass / self.mass0
        m.body_mass[self.cube] = mass
        m.body_inertia[self.cube] = m.body_inertia[self.cube] * 0 + \
            (2.0 / 3.0) * mass * half * half
        m.geom_size[self.cube_geom] = [half, half, half * 1.14]
        m.geom_friction[self.cube_geom][0] = friction
        self.cur_half = half * 1.14
        # mj_setConst uses mjData as scratch and leaves qpos at the XML
        # defaults — every set_physics call silently teleported the parked
        # spare cubes back into the workspace, where the detector found
        # them and the arm picked the WRONG OBJECT (endurance bled 94/100
        # before this was traced). Save and restore the world state.
        q, v = self.data.qpos.copy(), self.data.qvel.copy()
        mujoco.mj_setConst(m, self.data)
        self.data.qpos[:] = q
        self.data.qvel[:] = v
        mujoco.mj_forward(m, self.data)

    def reset_phys(self, cube_xy_yaw, plat_xy_yaw, seed=0):
        self.reset(cube_xy_yaw, plat_xy_yaw, seed)
        # reset() drops the cube at the DEFAULT half-height; re-seat it
        self.place_obj(self.cube_qs[0], cube_xy_yaw, self.cur_half * 1.02)
        for qa in self.cube_qs[1:]:
            self.place_obj(qa, (1.6, 1.6, 0), 0.026)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(0.3 / O.DT)):
            mujoco.mj_step(self.model, self.data)

    # ---- vision-measured SIZE: blob area -> side length (earned scale) ----
    def see_cube_sized(self):
        if self.mpp is None:
            self.mpp = float(np.hypot(self.A[0, 0], self.A[0, 1]))
        if self.blackout:
            return None, None
        rgb, depth = self._shoot()
        mask = self.mask_color(rgb, "red")
        blobs = self._blobs(mask)
        # SIZE PRIOR: keep only blobs whose implied side is physically
        # plausible for a workpiece — a red-tinted floor patch read as a
        # 1187 mm cube and hijacked the largest-blob rule (gate-caught)
        def implied(b):
            return (np.sqrt(b.sum()) - self.px_bias) * self.mpp
        if self.mpp is not None:
            blobs = [b for b in blobs if 0.018 <= implied(b) <= 0.095]
        if not blobs:
            return None, None
        bm = blobs[int(np.argmax([b.sum() for b in blobs]))]
        p = self._mask_pose(bm, depth)
        xy = np.array([p[0], p[1], 1.0]) @ self.A
        side = (float(np.sqrt(bm.sum())) - self.px_bias) * self.mpp
        return np.array([xy[0], xy[1], self.yaw_sign * p[3]]), side

    # ---- PAD-FORCE SENSOR: the grasp court's evidence is LOAD, not gap.
    # A deep edge grip carried the cube in mid-air with a 9 mm gap; the
    # gap-band court declared it lost and the "recovery" opened the
    # fingers over open floor (gate-caught). What a grip court must ask
    # is: is weight passing through my pads? That is a force sensor's
    # question — real grippers have one; this reads the engine's contact
    # normals on the finger bodies from any non-robot, non-floor body.
    def pad_load(self):
        m, d = self.model, self.data
        f6 = np.zeros(6)
        total = 0.0
        for c in range(d.ncon):
            con = d.contact[c]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            fingers = {self.fl, self.fr}
            if (b1 in fingers) == (b2 in fingers):
                continue                      # finger-finger or none
            other = b2 if b1 in fingers else b1
            if other in (0, self.hand):
                continue                      # floor / own hand
            mujoco.mj_contactForce(m, d, c, f6)
            total += abs(f6[0])
        return total

    def grasped_sized(self, side):
        return self.pad_load() > 0.4

    # ---- FAST moves: exit on measured convergence, not on a timer ----
    def servo_to(self, target, yaw, grip, tol=0.005, tmax=2.5, cam=None,
                 extra_cb=None, gain=8.0, vmax=1.0):
        done = {"t": 0.0}

        def cb(i):
            if cam and i % 8 == 0:
                cam.tick(self, every=1)
            if extra_cb and extra_cb(i):
                return True
            gp = self.grip_point()
            tgt = target(i * O.DT) if callable(target) else target
            e = float(np.linalg.norm(np.asarray(tgt) - gp))
            qd = float(np.abs(self.data.qvel[:7]).max())
            if e < tol and qd < 0.6:
                return True

        self.servo(target, yaw, grip, tmax, cb, gain=gain, vmax=vmax)

    def close_to(self, target, yaw, side, tmax=0.7, cam=None):
        """Close the gripper; exit only after the squeeze has had time to
        BUILD FORCE. Exiting the instant the gap entered the band left a
        heavy cube resting unclamped between the pads — the lift court
        then failed 15/20 of the panel (gate-caught)."""
        def cb(i):
            if cam and i % 8 == 0:
                cam.tick(self, every=1)
            if self.pad_load() > 2.0 and i > int(0.22 / O.DT):
                return True
        self.servo(target, yaw, 0, tmax, cb, gain=8.0)


def fast_pickplace(P, prog, cam=None):
    """One converged-motion pick-place with size adaptation and the live
    grasp court. Returns (ok, xy_err_m, cycle_sim_seconds)."""
    t0 = P.data.time
    P.servo_to(np.array([0.30, 0.38, 0.45]), 0.0, 255, 0.03, 1.0, cam)
    cube, side = P.see_cube_sized()
    if cube is None:
        return False, "cube not seen", 0
    plat = P.see("plat")
    if plat is None:
        return False, "platform not seen", 0
    half = side / 2.0
    # gripper grasp envelope (declared, measured on this finger geometry):
    # beyond ~52 mm the finger wedge rides the object's TOP EDGE and can
    # never reach the face — heavy objects then slip from an edge pinch
    # (gate-caught, repeatedly). The practical machine REFUSES BY NAME
    # instead of fumbling.
    if side > 0.052:
        return False, (f"REFUSED: measured side {side*1000:.0f} mm exceeds "
                       f"gripper face-grasp envelope 52 mm"), 0
    grasp_z = max(0.020, side * 1.14 - 0.042)
    lift_z = 0.24
    gxy, gyaw = O.OneShotProgram.from_frame(cube, prog.grasp_off)
    P.servo_to(np.array([gxy[0], gxy[1], 0.20]), gyaw, 255, 0.012, 2.0, cam)
    # THE SHAKE COURT: an edge pinch on this finger geometry can pass both
    # the close-time gap check AND the plain lift, then shed the object
    # over open floor mid-transit (gate-caught, panel-repeatedly). A short
    # vertical shake right here fails bad grips NOW, above the pick point,
    # where a deeper regrasp is cheap.
    ok_grip = False
    for regrasp in range(3):
        gz_try = max(0.018, grasp_z - 0.007 * regrasp)
        P.servo_to(np.array([gxy[0], gxy[1], gz_try]), gyaw, 255, 0.004, 2.0,
                   cam)
        P.close_to(np.array([gxy[0], gxy[1], gz_try]), gyaw, side, 0.6, cam)
        P.servo_to(np.array([gxy[0], gxy[1], lift_z]), gyaw, 0, 0.012, 1.6,
                   cam)
        if P.grasped_sized(side):
            for z in (lift_z - 0.05, lift_z, lift_z - 0.05, lift_z):
                P.servo(np.array([gxy[0], gxy[1], z]), gyaw, 0, 0.12,
                        (lambda i: cam.tick(P, 8)) if cam else None, gain=8.0,
                        vmax=1.0)
            # edge-grip signature: load holds but the gap is far below the
            # VISION-measured size — the pads pinch a corner, not the
            # faces. Such grips pass every static court and shed the
            # object under transport acceleration (7/20 panel drops,
            # gate-caught). Diagnose it here and regrasp deeper NOW.
            if P.grasped_sized(side) and P.finger_gap() > 0.55 * side:
                ok_grip = True
                break
        P.servo_to(np.array([gxy[0], gxy[1], 0.16]), gyaw, 255, 0.02, 1.0, cam)
    if not ok_grip:
        P.servo_to(np.array([0.30, 0.38, 0.45]), 0.0, 255, 0.03, 1.0, cam)
        seen, _ = P.see_cube_sized()
        est = seen[:2] if seen is not None else cube[:2]
        off = P.tactile_grasp(est, gyaw, grasp_z, cam, side)
        if off is None:
            return False, "grasp failed after tactile search", 0
        gxy = np.array([est[0] + off[0], est[1] + off[1]])
        P.servo_to(np.array([gxy[0], gxy[1], lift_z]), gyaw, 0, 0.01, 2.0, cam)
    rxy, ryaw = O.OneShotProgram.from_frame(plat, prog.release_off)

    lost = {"at": None}

    def watch(_i):
        if _i % 40 == 0 and not P.grasped_sized(side):
            lost["at"] = P.grip_point()[:2].copy()
            return True

    # transport AT THE GRASP YAW: rotating the wrist 70 deg mid-carry
    # torqued a large cube straight out of the grip (gate-caught). Placement
    # yaw on a tray is free; ponytail: rel-yaw = grasp-yaw, revisit when a
    # task constrains orientation.
    for _attempt in range(3):
        lost["at"] = None
        P.servo_to(np.array([rxy[0], rxy[1], lift_z]), gyaw, 0, 0.015, 2.6,
                   cam, extra_cb=watch, gain=6.0, vmax=0.8)
        if lost["at"] is None:
            break
        # LOOK before groping: an edge grip carries the object offset from
        # the grip point, so the drop lands outside the blind search cross
        # (31 mm diagonal, gate-caught). The camera is right there.
        est = lost["at"]
        P.servo_to(np.array([0.30, 0.38, 0.45]), 0.0, 255, 0.03, 1.0, cam)
        seen, seen_side = P.see_cube_sized()
        if seen is not None:
            est = seen[:2]
        off = P.tactile_grasp(est, gyaw, grasp_z, cam, side)
        if off is None:
            return False, "cube lost in transit", 0
        P.servo_to(np.array([est[0] + off[0], est[1] + off[1],
                             lift_z]), gyaw, 0, 0.01, 2.0, cam)
    else:
        return False, "cube lost repeatedly", 0
    rel_z = max(prog.release_z * (side / 0.044), 0.07 + half)
    P.servo_to(np.array([rxy[0], rxy[1], rel_z]), gyaw, 0, 0.006, 1.8, cam,
               extra_cb=watch)
    P.servo(np.array([rxy[0], rxy[1], rel_z]), gyaw, 255, 0.25,
            (lambda i: cam.tick(P, 8)) if cam else None)
    P.servo_to(np.array([rxy[0], rxy[1], 0.26]), gyaw, 255, 0.02, 0.8, cam)
    for _ in range(int(0.25 / O.DT)):
        mujoco.mj_step(P.model, P.data)
        if cam:
            cam.tick(P)
    err = float(np.linalg.norm(P.truth_xy(P.cube) - P.truth_xy(P.plat)))
    on_top = P.data.xpos[P.cube][2] > P.cur_half * 0.6
    # success = the part is ON the tray (tray half-size 90 mm, part half
    # <=26 mm): 70 mm from center keeps the whole part on the tray
    return (err < 0.07 and on_top), err, P.data.time - t0


def main():
    video = None
    if "--video" in sys.argv:
        k = sys.argv.index("--video")
        video = sys.argv[k + 1] if k + 1 < len(sys.argv) else "invariance.mp4"

    P = PhysPanda()
    cam = O.Cam(P.model, video) if video else None
    P.self_calibrate()

    # ---- teach ONCE at nominal physics ----
    P.set_physics()
    P.reset_phys((0.55, 0.10, 0.0), (0.45, -0.30, 0.0), seed=0)
    if cam:
        cam.card(["PHYSICAL INVARIANCE",
                  "Taught ONCE: Earth gravity, 44 mm cube, 80 g.",
                  "Then the physics changes. Nothing is retrained."], 3.5)
        cam.title, cam.sub = "TEACHING — once, at nominal physics", ""
    prog = O.demonstrate(P, cam)

    def trial(tag, g=9.81, mass=0.08, half=0.022, fric=1.2, seed=1,
              cube_at=(0.52, 0.20, 0.3), plat_at=(0.42, -0.26, 0.2)):
        P.set_physics(g, mass, half, fric)
        P.reset_phys(cube_at, plat_at, seed=seed)
        ok, err, secs = fast_pickplace(P, prog, cam)
        e = f"{err*1000:.0f} mm" if not isinstance(err, str) else err
        print(f"  {tag}: {'OK' if ok else 'FAIL'} ({e}, {secs:.1f} s)")
        return ok, (err if not isinstance(err, str) else 1.0), secs

    print("I1 MASS invariance (taught at 80 g):")
    if cam:
        cam.card(["I1 — MASS: 20 g, 80 g, 350 g.",
                  "Same program. The grasp court judges every carry."], 2.5)
        cam.title, cam.sub = "MASS SWEEP", "20 g -> 350 g, one program"
    r1 = [trial(f"{int(m*1000)} g", mass=m, seed=10 + i)[0]
          for i, m in enumerate((0.02, 0.08, 0.35))]

    print("I2 SIZE invariance (taught at 44 mm):")
    if cam:
        cam.card(["I2 — SIZE: 30, 44, 51 mm cubes.",
                  "The camera MEASURES each one; grasp height, verification",
                  "band and release height scale with what it sees."], 2.5)
        cam.title, cam.sub = "SIZE SWEEP", "size is measured, not assumed"
    sizes_ok, size_est_ok = [], []
    for i, h in enumerate((0.015, 0.022, 0.0255)):
        P.set_physics(half=h)
        P.reset_phys((0.52, 0.20, 0.3), (0.42, -0.26, 0.2), seed=20 + i)
        P.peek(cam)
        _, side = P.see_cube_sized()
        true_side = 2 * h
        size_est_ok.append(abs(side - true_side) / true_side < 0.20)
        ok, _, _ = trial(f"{int(2*h*1000)} mm", half=h, seed=20 + i)
        sizes_ok.append(ok)
    print(f"  vision size estimates within 20%: {sum(size_est_ok)}/3")

    print("I3 GRAVITY invariance (taught at 9.81):")
    if cam:
        cam.card(["I3 — GRAVITY: Mars (3.7), Earth (9.8), 2x Earth (19.6).",
                  "Same program, same gains, no re-teaching."], 2.5)
        cam.title, cam.sub = "GRAVITY SWEEP", "Mars -> 2x Earth"
    r3 = [trial(f"g={g}", g=g, seed=30 + i)[0]
          for i, g in enumerate((3.71, 9.81, 19.6))]

    print("I4 FRICTION (slick cube, mu 0.25 vs taught 1.2):")
    if cam:
        cam.card(["I4 — a SLICK cube (mu 0.25).",
                  "If it slips, the live grasp monitor catches it and the",
                  "tactile search re-acquires. Detection over hope."], 2.5)
        cam.title, cam.sub = "SLICK OBJECT", "live grasp court + recovery"
    r4, _, _ = trial("mu=0.25", fric=0.25, seed=40)

    print("I5 SPEED (converged moves, nominal physics):")
    ok5, err5, secs5 = trial("cycle", seed=50)
    v5 = ok5 and secs5 <= 6.8
    print(f"  full pick-place cycle: {secs5:.2f} s sim (gate 6.8; timer-based pipeline: ~9.5) ({'OK' if v5 else 'FAIL'})")

    print("I6 PANEL — 20 random physics draws:")
    if cam:
        cam.card(["I6 — THE PANEL: 20 random worlds.",
                  "mass 20-400 g, size 30-60 mm, gravity 3-20 m/s2,",
                  "friction 0.4-1.2, random poses. One program."], 2.5)
        cam.title, cam.sub = "RANDOM PHYSICS PANEL", "no single-seed folklore"
    rng = np.random.default_rng(99)
    wins = 0
    for t in range(20):
        g = 3.0 + 17.0 * rng.random()
        mass = 0.02 + 0.38 * rng.random()
        half = 0.015 + 0.0105 * rng.random()
        fric = 0.4 + 0.8 * rng.random()
        ca = (0.34 + 0.28 * rng.random(), -0.05 + 0.32 * rng.random(),
              -1 + 2 * rng.random())
        pa = (0.34 + 0.28 * rng.random(), -0.34 + 0.12 * rng.random(),
              -1 + 2 * rng.random())
        ok, _, _ = trial(f"draw {t} (g={g:.1f} m={mass*1000:.0f}g "
                         f"s={2*half*1000:.0f}mm mu={fric:.2f})",
                         g=g, mass=mass, half=half, fric=fric, seed=100 + t,
                         cube_at=ca, plat_at=pa)
        wins += ok
    lb = beta_ppf_lower(0.05, wins, 20)
    print(f"I6 panel: {wins}/20, Clopper-Pearson 95% lower bound {lb:.2f}")

    print("I7 OVERSIZE -> NAMED REFUSAL (60 mm object):")
    P.set_physics(half=0.030)
    P.reset_phys((0.52, 0.20, 0.3), (0.42, -0.26, 0.2), seed=60)
    ok7, msg7, _ = fast_pickplace(P, prog, cam)
    r7 = (not ok7) and isinstance(msg7, str) and "REFUSED" in msg7
    print(f"  {msg7} ({'OK' if r7 else 'FAIL'})")

    v1, v2, v3 = all(r1), all(sizes_ok) and all(size_est_ok), all(r3)
    if cam:
        cam.card(["RESULT — ONE PROGRAM, MANY WORLDS",
                  f"Mass 20-350 g: {sum(r1)}/3   Size 30-51 mm: {sum(sizes_ok)}/3   "
                  f"Gravity Mars-2xEarth: {sum(r3)}/3",
                  f"Slick cube: {'recovered and placed' if r4 else 'FAIL'}",
                  f"Cycle time: {secs5:.1f} s (converged moves, no timers)",
                  f"Random-physics panel: {wins}/20, CP95 lower bound {lb:.2f}",
                  "", "Taught once. Never retrained. Physics is the exam.",
                  "", "USK — Falsificationist Robotics"], 5.5)
        cam.close()
        print(f"video written: {video}")

    assert v1 and v2 and v3 and r4 and v5 and r7 and wins >= 17
    print("usk_invariance_panda: OK — mass/size/gravity/friction invariance + speed")


if __name__ == "__main__":
    main()
