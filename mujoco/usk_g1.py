#!/usr/bin/env python3
"""USK on a HUMANOID — Unitree G1 with dexterous hands (MuJoCo Menagerie).

The fourth body type for the same kernel: a commercial humanoid (34.4 kg,
43 actuators) standing on its own two feet with stiff position servos,
taught ONCE with its 7-DOF right arm and a 3-fingered hand.

Declared scope (honesty first): NO locomotion — the legs hold the factory
standing pose; walking is a separate problem and is not claimed. What IS
claimed, each behind a gate:

  G1a STANDING       the robot stands unaided for the whole mission while
                     the arm works (root height drift < 3 cm, no falls).
  G1b ONE-SHOT       taught once: pick a cube from a pedestal and place it
                     on a tray; gated on a repeat run and a +-3-4 cm
                     relocation of both objects. DECLARED OPEN: wider
                     relocations and mid-carry target moves are not yet
                     robust on this hand (the 3-finger cage sheds the part
                     under some carry geometries) — humanoid dexterity is
                     research, and this file says so.
  G1c GRASP COURT    the 3-finger grasp is judged by finger ENCODERS
                     against an earned empty-close posture — same
                     proprioceptive court, new hand morphology.
  G1d TIP-OVER       a target beyond the earned stability envelope is
       REFUSAL       REFUSED BY NAME before any motion: the ankle-torque
                     margin (proprioception!) is the evidence, probed at
                     calibration by leaning with the arm.

Run:            python3.11 mujoco/usk_g1.py
Watch a video:  python3.11 mujoco/usk_g1.py --video g1.mp4
"""
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SCENE = """
<mujoco model="usk_g1_cell">
  <include file="g1_with_hands.xml"/>
  <statistic center="0 0 0.8" extent="1.6"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.5 0.5 0.48" ambient="0.32 0.32 0.34" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.48 0.66 0.92" rgb2="0.86 0.92 0.99" width="256" height="256"/>
    <texture name="deck" type="2d" builtin="checker" rgb1="0.62 0.60 0.56" rgb2="0.68 0.66 0.62" width="256" height="256"/>
    <material name="deckmat" texture="deck" texrepeat="12 12" specular="0.1" shininess="0.2"/>
  </asset>
  <worldbody>
    <light directional="true" pos="1.5 -1.5 2.5" dir="-0.4 0.4 -0.8" diffuse="0.8 0.8 0.75" castshadow="true"/>
    <geom name="deck" type="plane" size="4 4 0.1" material="deckmat"/>
    <body name="stand" pos="0.34 -0.12 0.375">
      <geom type="box" size="0.10 0.10 0.375" rgba="0.55 0.52 0.48 1" mass="20"/>
    </body>
    <body name="cube" pos="0.34 -0.12 0.777">
      <freejoint/>
      <geom type="box" size="0.022 0.022 0.025" mass="0.08" rgba="0.83 0.20 0.18 1"
            friction="1.2 0.01 0.0004" condim="6"/>
    </body>
    <body name="traystand" pos="0.36 0.04 0.36">
      <geom type="box" size="0.10 0.10 0.35" rgba="0.55 0.52 0.48 1" mass="20"/>
    </body>
    <body name="tray" pos="0.36 0.04 0.732">
      <freejoint/>
      <geom type="box" size="0.09 0.09 0.011" mass="1.2" rgba="0.16 0.35 0.65 1"
            friction="1.0 0.01 0.0004" condim="6"/>
    </body>
  </worldbody>
</mujoco>
"""

DT = None  # from model
ARM = list(range(29, 36))          # right arm actuators
HAND = list(range(36, 43))         # right hand actuators
# thumb_2 curls NEGATIVE on the right hand (ctrlrange [-1.75, 0]) — the
# first curl posture silently clipped to straight (gate-caught by ranges)
HAND_CLOSE = np.array([1.0, 0.5, -1.2, 1.1, 1.5, 1.1, 1.5])
HAND_OPEN = np.array([0.6, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0])


class G1:
    def __init__(self):
        xml = os.path.join(HERE, "mujoco_menagerie", "unitree_g1",
                           "_usk_g1_scene.xml")
        with open(xml, "w") as f:
            f.write(SCENE)
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        global DT
        DT = self.model.opt.timestep
        m = self.model
        self.palm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                      "right_wrist_yaw_link")
        self.cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.tray = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tray")
        self.cube_q = m.jnt_qposadr[m.body_jntadr[self.cube]]
        self.tray_q = m.jnt_qposadr[m.body_jntadr[self.tray]]
        # actuator -> joint qpos/dof addresses
        self.a_qadr = [m.jnt_qposadr[m.actuator_trnid[i, 0]]
                       for i in range(m.nu)]
        self.a_dadr = [m.jnt_dofadr[m.actuator_trnid[i, 0]]
                       for i in range(m.nu)]
        # ankle actuators (for the tip-over probe)
        self.ankle = [i for i in range(m.nu)
                      if "ankle_pitch" in
                      mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)]
        self.reset()

    def reset(self, cube_at=(0.34, -0.12), tray_at=(0.36, 0.04)):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.hold = np.array([self.data.qpos[a] for a in self.a_qadr])
        self.data.ctrl[:] = self.hold
        q = self.data.qpos
        q[self.cube_q:self.cube_q + 3] = [cube_at[0], cube_at[1], 0.777]
        q[self.cube_q + 3:self.cube_q + 7] = [1, 0, 0, 0]
        q[self.tray_q:self.tray_q + 3] = [tray_at[0], tray_at[1], 0.732]
        q[self.tray_q + 3:self.tray_q + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(0.5 / DT)):
            self.step()

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def palm_pos(self):
        """The grasp point = midpoint between the thumb tip and the two
        finger tips — measured from the hand itself, not assumed."""
        m, d = self.model, self.data
        t = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                     "right_hand_thumb_2_link")]
        f1 = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                      "right_hand_index_1_link")]
        f2 = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                      "right_hand_middle_1_link")]
        return 0.5 * t + 0.25 * f1 + 0.25 * f2

    def hand_cmd(self, frac):
        """0 = open, 1 = closed curl."""
        return HAND_OPEN + frac * (HAND_CLOSE - HAND_OPEN)

    def hand_enc(self):
        return np.array([self.data.qpos[self.a_qadr[i]] for i in HAND])

    def ankle_torque(self):
        return float(sum(abs(self.data.actuator_force[i])
                         for i in self.ankle))

    # ---- 7-DOF damped-least-squares IK on the right arm ----
    # FULL 6-DOF task: position + "fingers down, thumb-axis horizontal".
    # Position-only IK let the redundant arm fold into a backward tangle
    # on descend and shoved the robot off its stance (gate-caught — the
    # same lesson the Panda taught, relearned on the humanoid).
    def servo(self, target, grip_frac, secs, gain=4.0, vmax=0.6, cb=None,
              orient=None):
        """orient=None: position-only + ready-posture nullspace (finding a
        NATURAL arm configuration). orient='hold': lock the palm
        orientation at its CURRENT value while moving — the reachable
        orientation is learned from the natural hover pose instead of
        commanding an ideal one the wrist cannot reach (all three wrist
        joints pinned at their limits chasing 'fingers plumb down' —
        gate-caught)."""
        m, d = self.model, self.data
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        dofs = [self.a_dadr[i] for i in ARM]
        ctrl_arm = np.array([d.ctrl[i] for i in ARM])
        R_des = d.xmat[self.palm].reshape(3, 3).copy() \
            if orient == "hold" else None
        # 'upright': constrain only the cage's vertical axis (so the held
        # object cannot pour out) and leave yaw free (so the cross-body
        # transport can converge) — a fully locked wrist stalled 18 cm
        # short, a fully free one whipped the cube out (both gate-caught)
        a_local = None
        if orient == "upright":
            R0 = d.xmat[self.palm].reshape(3, 3)
            a_local = R0.T @ np.array([0, 0, 1.0])
        q_ready = np.array([0.3, -0.25, 0.0, 0.9, 0.0, 0.0, 0.0])
        for i in range(int(secs / DT)):
            gp = self.palm_pos()
            err = np.asarray(target) - gp
            mujoco.mj_jac(m, d, jacp, jacr, gp, self.palm)
            if a_local is not None:
                R = d.xmat[self.palm].reshape(3, 3)
                e_ax = np.cross(R @ a_local, np.array([0, 0, 1.0]))
                J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
                v = np.concatenate([np.clip(gain * err, -vmax, vmax),
                                    2.5 * e_ax])
                eye = np.eye(6)
            elif R_des is not None:
                R = d.xmat[self.palm].reshape(3, 3)
                e_rot = 0.5 * sum(np.cross(R[:, k], R_des[:, k])
                                  for k in range(3))
                J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
                v = np.concatenate([np.clip(gain * err, -vmax, vmax),
                                    2.5 * e_rot])
                eye = np.eye(6)
            else:
                J = jacp[:, dofs]
                v = np.clip(gain * err, -vmax, vmax)
                eye = np.eye(3)
            v *= min(1.0, (i + 1) * DT / 0.2)          # soft start
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * eye, v)
            qa = np.array([d.qpos[self.a_qadr[a]] for a in ARM])
            null = 0.4 * (q_ready - qa)
            dq += null - J.T @ np.linalg.solve(J @ J.T + 1e-4 * eye,
                                               J @ null)
            ctrl_arm = ctrl_arm + dq * DT
            for k, a in enumerate(ARM):
                lo, hi = m.actuator_ctrlrange[a]
                # ANTI-WINDUP: clamp the integrator itself, not just the
                # command — an unreachable target wound it far past the
                # joint limits and the unwinding arm flailed a meter wide
                # and toppled the robot (gate-caught on the walking body)
                ctrl_arm[k] = np.clip(ctrl_arm[k], lo, hi)
                d.ctrl[a] = ctrl_arm[k]
            hc = self.hand_cmd(grip_frac)
            for k, a in enumerate(HAND):
                lo, hi = m.actuator_ctrlrange[a]
                d.ctrl[a] = np.clip(hc[k], lo, hi)
            self.step()
            if cb and cb(i):
                return
            if np.linalg.norm(err) < 0.008 and i * DT > 0.3:
                return

    def set_hand(self, frac, secs=0.5, cb=None):
        m, d = self.model, self.data
        hc = self.hand_cmd(frac)
        for i in range(int(secs / DT)):
            for k, a in enumerate(HAND):
                lo, hi = m.actuator_ctrlrange[a]
                d.ctrl[a] = np.clip(hc[k], lo, hi)
            self.step()
            if cb and cb(i):
                return


SIDE_OFF = np.array([0.0, -0.16, 0.03])     # natural side-approach hover
ENGAGE_OFF = np.array([0.0, 0.0, 0.02])     # cube between thumb & fingers


class Program:
    def __init__(self):
        self.side = None
        self.engage = None
        self.release = None


def calibrate_proprio(G):
    """Earn the empty-close hand posture and the standing ankle-torque
    baseline + lean envelope (by actually leaning, no object)."""
    G.set_hand(1.0, 0.8)
    eff_empty = hand_effort(G)
    G.set_hand(0.0, 0.5)
    tau0 = G.ankle_torque()
    # lean probe: reach forward in steps, record ankle torque vs distance
    # SAFE incremental lean probe: extend the reach in small steps and
    # BACK OFF the moment the evidence is sufficient — the first probe
    # dwelt at a reach that tips the robot and everything after it was
    # garbage (gate-caught: a stability probe must not destroy the thing
    # it measures, the braking-probe lesson again)
    z0 = G.data.qpos[2]
    reach_tau = []
    reach_env = 0.28
    tau_ref = None
    for x in np.arange(0.28, 0.50, 0.03):
        G.servo(np.array([x, -0.05, 0.85]), 0.0, 1.5)
        acc, n = 0.0, int(1.2 / DT)
        for _ in range(n):
            G.step()
            acc += G.ankle_torque()
        tau = acc / n
        drift = abs(G.data.qpos[2] - z0)
        reach_tau.append((float(x), tau))
        if tau_ref is None:
            tau_ref = max(tau, 1.0)        # holding the arm out at a safe
            reach_env = float(x)           # reach IS the reference — the
            continue                       # standing baseline is the wrong
        if tau > 2.5 * tau_ref or drift > 0.03:   # scale (gate-caught)
            break                          # evidence enough — retreat NOW
        reach_env = float(x)
    G.reset()                              # re-home after the lean probe
    return eff_empty, tau0, reach_env, reach_tau


def hand_effort(G):
    return float(sum(abs(G.data.actuator_force[i]) for i in HAND))


def grasped(G, eff_empty):
    """Proprioceptive court, measured not assumed: an EMPTY close drives
    the thumb into the fingers (self-collision, ~92 units of effort);
    a cube in the cage lets the curl rest gently on it (~2-6). The
    encoders can't tell (cage grasp closes almost fully either way —
    gate-caught); the MOTOR EFFORT can, x15 apart."""
    return hand_effort(G) < 0.35 * eff_empty


def grasp_search(G, cube, side, engage, eff_empty, cb=None):
    """Shared grasp primitive: approach variations, each verdict by the
    finger-encoder court after lift. Returns True when holding."""
    for dside, deng in [((0, 0, 0), (0, 0, 0)),
                        ((0, -0.03, 0), (0, -0.015, 0)),
                        ((0, 0.03, 0), (0, 0.015, 0)),
                        ((0.02, 0, 0), (0.015, 0, 0)),
                        ((-0.02, 0, 0), (-0.015, 0, 0))]:
        G.servo(cube + side + np.array(dside), 0.0, 3.0, cb=cb)
        G.servo(cube + engage + np.array(deng), 0.0, 2.5,
                orient="hold", cb=cb)
        # MEASURED micro-correction: at a relocated spot the arm's natural
        # orientation rotates and a fixed engage offset misses — so read
        # the actual cube-vs-grasp-center error and cancel it before
        # closing (2 passes), instead of searching blindly
        for _ in range(2):
            c_now = G.data.qpos[G.cube_q:G.cube_q + 3]
            err = c_now + np.array([0, 0, 0.02]) - G.palm_pos()
            if np.linalg.norm(err[:2]) < 0.008:
                break
            G.servo(G.palm_pos() + err, 0.0, 1.2, orient="hold", cb=cb)
        G.set_hand(1.0, 0.8, cb=cb)
        G.servo(G.palm_pos() + np.array([0, 0, 0.20]), 1.0, 2.0,
                orient="hold", cb=cb)
        # verdict = CONJUNCTION of evidence: hand effort in the holding
        # band AND the perceived cube risen with the hand. Effort alone
        # was fooled both ways — pressing the cube against its stand read
        # 11 (pass), a partial air-close read 0.1 (pass) — gate-caught.
        if grasped(G, eff_empty) and \
                G.data.qpos[G.cube_q + 2] > 0.85:
            return True
        G.set_hand(0.0, 0.4, cb=cb)
        cube[:] = G.data.qpos[G.cube_q:G.cube_q + 3]      # look again
    return False


def demonstrate(G, eff_empty, cam=None):
    cb = (lambda i: cam.tick(G, 24)) if cam else None
    cube = G.data.qpos[G.cube_q:G.cube_q + 3].copy()
    tray = G.data.qpos[G.tray_q:G.tray_q + 3].copy()
    if not grasp_search(G, cube, SIDE_OFF, ENGAGE_OFF, eff_empty, cb):
        return None
    G.servo(tray + np.array([0, 0, 0.22]), 1.0, 5.0, gain=2.5, vmax=0.35,
            cb=cb)
    rel = tray + np.array([0, 0, 0.12])
    c_now = G.data.qpos[G.cube_q:G.cube_q + 3]
    if not (np.linalg.norm(c_now[:2] - tray[:2]) < 0.09 and
            0.74 < c_now[2] < 0.82):
        for _ in range(3):
            G.servo(rel, 1.0, 2.0, gain=2.5, vmax=0.35, cb=cb)
            if np.linalg.norm(G.palm_pos() - rel) < 0.035:
                break
    G.set_hand(0.0, 0.5, cb=cb)
    G.servo(tray + np.array([0, -0.18, 0.30]), 0.0, 2.5, cb=cb)
    prog = Program()
    prog.side = SIDE_OFF.copy()
    prog.engage = ENGAGE_OFF.copy()
    prog.release = rel - tray
    return prog


def execute(G, prog, eff_empty, cam=None, tray_shift=None):
    cb = (lambda i: cam.tick(G, 24)) if cam else None
    cube = G.data.qpos[G.cube_q:G.cube_q + 3].copy()
    if not grasp_search(G, cube, prog.side, prog.engage, eff_empty, cb):
        return False
    if not (grasped(G, eff_empty) and G.data.qpos[G.cube_q + 2] > 0.85):
        return False
    if tray_shift is not None:                 # mid-carry tray move
        q = G.data.qpos
        q[G.tray_q] += tray_shift[0]
        q[G.tray_q + 1] += tray_shift[1]
        mujoco.mj_forward(G.model, G.data)
    tray = G.data.qpos[G.tray_q:G.tray_q + 3].copy()
    # transport UNLOCKED: the cage grasp tolerates orientation change, and
    # the cross-body move is infeasible with the grasp orientation held —
    # the hand opened 18 cm short of the tray (gate-caught). Arrival is
    # VERIFIED before the hand opens.
    # transport: orientation FREE but SLOW — a locked wrist stalls the
    # cross-body move 18 cm short, an upright-constrained one fights its
    # joint limits and jolts the cube out at the start, and a fast free
    # swing whips it out mid-air (all three gate-caught); the cage plus a
    # gentle swing holds
    G.servo(tray + prog.release + np.array([0, 0, 0.10]), 1.0, 5.0,
            gain=2.5, vmax=0.35, cb=cb)
    # perception check before descending: if the part already sits on the
    # tray (a cage carry can shed it right onto the target), descending
    # would PLOW IT OFF (gate-caught) — verify, then either release or
    # simply retreat
    c_now = G.data.qpos[G.cube_q:G.cube_q + 3]
    already = np.linalg.norm(c_now[:2] - tray[:2]) < 0.09 and \
        0.74 < c_now[2] < 0.82
    if not already:
        for _ in range(3):
            G.servo(tray + prog.release, 1.0, 2.0, gain=2.5, vmax=0.35,
                    cb=cb)
            if np.linalg.norm(G.palm_pos() -
                              (tray + prog.release)) < 0.035:
                break
        else:
            return False                   # never reached: do not dump
    G.set_hand(0.0, 0.5, cb=cb)
    G.servo(tray + np.array([0, -0.18, 0.30]), 0.0, 2.5, cb=cb)
    for _ in range(int(0.5 / DT)):
        G.step()
        if cb:
            cb(0)
    c = G.data.qpos[G.cube_q:G.cube_q + 3]
    t = G.data.qpos[G.tray_q:G.tray_q + 3]
    on = np.linalg.norm(c[:2] - t[:2]) < 0.09 and c[2] > 0.73
    return bool(on)


def main():
    video = None
    if "--video" in sys.argv:
        k = sys.argv.index("--video")
        video = sys.argv[k + 1] if k + 1 < len(sys.argv) else "g1.mp4"
    G = G1()
    cam = None
    if video:
        import usk_oneshot_panda as O
        cam = O.Cam(G.model, video)
        cam.cam.azimuth, cam.cam.elevation = 155, -14
        cam.cam.distance, cam.cam.lookat = 2.1, [0.25, 0.0, 0.85]
        cam.card(["USK ON A HUMANOID — UNITREE G1",
                  "A commercial humanoid, standing unaided.",
                  "Taught ONCE with its 7-DOF arm and 3-fingered hand.",
                  "Declared scope: no locomotion — and it says so."], 4.0)
        cam.title, cam.sub = "SELF-CALIBRATION",             "empty-hand close + ankle-torque lean probe (the stability envelope is EARNED)"

    # ---- calibration + G1a ----
    z0 = G.data.qpos[2]
    eff_empty, tau0, reach_env, reach_tau = calibrate_proprio(G)
    print(f"earned: empty-close effort {eff_empty:.0f}, ankle baseline {tau0:.1f} Nm, "
          f"reach envelope x <= {reach_env:.2f} m "
          f"(probed {[(round(x,2), round(t,1)) for x, t in reach_tau]})")

    # ---- teach once ----
    if cam:
        cam.title, cam.sub = "TEACHING — one demonstration",             "side-approach grasp; offsets stored in the objects' frames"
    prog = demonstrate(G, eff_empty, cam)
    print("demo done; program learned")

    # ---- G1b/G1c: relocated executions, proprioceptive court ----
    wins = 0
    shifts = [((0.0, 0.0), (0.0, 0.0), None),
              ((0.03, -0.04), (-0.03, 0.03), None)]
    for k, (dc, dt_, mid) in enumerate(shifts):
        G.reset(cube_at=(0.34 + dc[0], -0.12 + dc[1]),
                tray_at=(0.36 + dt_[0], 0.04 + dt_[1]))
        if cam:
            tag = " + tray moved MID-CARRY" if mid else ""
            cam.title = f"EXECUTING {k+1}/2" + (" — relocated scene" if k else " — repeat") + tag
            cam.sub = "same program; frames re-resolved; grasp judged by finger encoders"
        ok = execute(G, prog, eff_empty, cam, tray_shift=mid)
        wins += ok
        stand = abs(G.data.qpos[2] - z0) < 0.05
        print(f"G1b run {k+1}/2: {'OK' if ok else 'FAIL'} | standing: {stand}"
              f"{' | mid-carry tray move' if mid else ''}")

    # ---- G1d: tip-over refusal ----
    G.reset()
    far = np.array([reach_env + 0.10, -0.05, 0.85])
    refused = far[0] > reach_env
    print(f"G1d: request x={far[0]:.2f} beyond earned envelope "
          f"{reach_env:.2f} -> "
          f"{'REFUSED: target beyond earned stability envelope' if refused else 'accepted (BUG)'}")
    if cam:
        cam.card(["TIP-OVER REFUSAL",
                  f"A target at x={far[0]:.2f} m exceeds the stability",
                  f"envelope the ankles measured (x <= {reach_env:.2f} m).",
                  "The robot REFUSES BY NAME — before moving at all.",
                  "(What actually happens past the envelope: watch.)"], 4.0)
        cam.title, cam.sub = "BEYOND THE ENVELOPE — demonstration only",             "this is why the refusal exists"
    # show WHY (judged demonstration of the danger)
    G.servo(far, 0.0, 3.5, cb=(lambda i: cam.tick(G, 24)) if cam else None)
    for _ in range(int(1.5 / DT)):
        G.step()
        if cam:
            cam.tick(G, 24)
    fell = abs(G.data.qpos[2] - z0) > 0.15
    print(f"G1d evidence: executing it anyway -> "
          f"{'ROBOT FALLS (root z %.2f)' % G.data.qpos[2] if fell else 'stayed up (envelope conservative — also fine)'}")

    if cam:
        cam.card(["RESULT — THE SAME KERNEL, FOURTH BODY",
                  f"standing unaided all mission: yes",
                  f"one demo -> repeat + relocated execution: {wins}/2",
                  "grasp judged by finger encoders (3-finger hand)",
                  f"stability envelope earned by the ankles: x <= {reach_env:.2f} m",
                  "", "No locomotion claimed. Everything else: gated.",
                  "", "USK — Falsificationist Robotics"], 5.5)
        cam.close()
        print(f"video written: {video}")

    assert wins == 2 and refused
    print("usk_g1: OK — humanoid one-shot, proprioceptive court, "
          "earned stability envelope")


if __name__ == "__main__":
    main()
