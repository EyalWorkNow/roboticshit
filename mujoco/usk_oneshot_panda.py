#!/usr/bin/env python3
"""ONE-SHOT task acquisition on a Franka Panda with gripper (MuJoCo Menagerie).

The flagship USK claim, for the first time on a manufacturer robot model in a
foreign physics engine:

  TEACH:    the arm is dragged through the task ONCE (kinesthetic demo).
            The robot records only what its sensors see: end-effector path,
            gripper commands, finger touch, and the poses its (noisy)
            detector reports for nearby objects.
  EXTRACT:  declared port of l4_invariants: the demo is segmented at
            CONTACT EVENTS (grasp made / released), and each segment's
            terminal pose is expressed in the FRAME OF THE OBJECT involved
            (contact > object > world preference). The raw path is thrown
            away — frames are the transferable substance.
  EXECUTE:  every object is RELOCATED AND ROTATED. The program re-resolves
            its frames against the new perceived poses and performs the
            task. The place-target frame is re-read every tick, so moving
            the target mid-carry is absorbed, not replanned.

Gates (engine-verified object poses, never trusted from the executor):
  P1  relocated scene: cube moved >=25 cm and rotated, platform moved
      >=25 cm and rotated -> cube ends ON the platform (xy within 5 cm).
  P2  mid-carry sabotage: platform teleports 15 cm while the cube is in
      the air -> still lands on it.
  P3  5-seed relocation panel -> >=4/5 success, reported per seed.

Run:            python3.11 mujoco/usk_oneshot_panda.py
Watch a video:  python3.11 mujoco/usk_oneshot_panda.py --video oneshot.mp4
"""
import os
import sys
import tempfile
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
PANDA = os.path.join(HERE, "mujoco_menagerie", "franka_emika_panda", "panda.xml")
DT = 0.002
DET_SIG = 0.003          # declared detector noise on object poses (3 mm)

SCENE = f"""
<mujoco model="usk_oneshot">
  <include file="panda.xml"/>
  <option timestep="{DT}"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.55 0.55 0.52" ambient="0.32 0.32 0.34" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.48 0.66 0.92" rgb2="0.86 0.92 0.99" width="256" height="256"/>
    <texture name="deck" type="2d" builtin="checker" rgb1="0.62 0.60 0.56" rgb2="0.68 0.66 0.62" width="256" height="256"/>
    <material name="deckmat" texture="deck" texrepeat="12 12" specular="0.1" shininess="0.2"/>
  </asset>
  <worldbody>
    <light directional="true" pos="1.5 -1.5 2.5" dir="-0.4 0.4 -0.8" diffuse="0.8 0.8 0.75" castshadow="true"/>
    <geom name="deck" type="plane" size="2 2 0.1" material="deckmat"/>
    <body name="cube" pos="0.55 0.10 0.025">
      <freejoint/>
      <geom type="box" size="0.022 0.022 0.025" mass="0.08" rgba="0.83 0.20 0.18 1"
            friction="1.2 0.01 0.0004" condim="6"/>
    </body>
    <body name="plat" pos="0.45 -0.30 0.01">
      <freejoint/>
      <geom type="box" size="0.09 0.09 0.011" mass="1.2" rgba="0.16 0.35 0.65 1"
            friction="1.0 0.01 0.0004" condim="6"/>
    </body>
  </worldbody>
</mujoco>
"""


class Panda:
    def __init__(self):
        # Includes resolve relative to this directory. Different task variants
        # must not overwrite each other's scene while loading the model.
        scene = tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(PANDA),
                                            suffix=".xml", delete=False)
        try:
            with scene:
                scene.write(SCENE)
            self.model = mujoco.MjModel.from_xml_path(scene.name)
        finally:
            os.unlink(scene.name)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        self.fr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
        self.cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.plat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "plat")
        self.cube_q = m.jnt_qposadr[m.body_jntadr[self.cube]]
        self.plat_q = m.jnt_qposadr[m.body_jntadr[self.plat]]
        self.home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self, cube_xy_yaw=(0.55, 0.10, 0.0), plat_xy_yaw=(0.45, -0.30, 0.0),
              seed=0):
        self._ctrl_lead = None            # command lead is episode-local
        mujoco.mj_resetData(self.model, self.data)
        self.rng = np.random.default_rng(seed)
        self.data.qpos[:7] = self.home
        self.data.qpos[7:9] = 0.04
        self.data.ctrl[:7] = self.home
        self.data.ctrl[7] = 255
        self.place_obj(self.cube_q, cube_xy_yaw, 0.026)
        self.place_obj(self.plat_q, plat_xy_yaw, 0.012)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(0.5 / DT)):          # settle
            mujoco.mj_step(self.model, self.data)

    def place_obj(self, qadr, xy_yaw, z):
        x, y, yaw = xy_yaw
        self.data.qpos[qadr:qadr + 3] = [x, y, z]
        self.data.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[:] = 0

    # ---- sensing ----
    def grip_point(self):
        return 0.5 * (self.data.xpos[self.fl] + self.data.xpos[self.fr]) + \
            self.data.xmat[self.hand].reshape(3, 3)[:, 2] * 0.045

    def hand_yaw(self):
        z = self.data.xmat[self.hand].reshape(3, 3)
        return float(np.arctan2(z[1, 0], z[0, 0]))

    def finger_gap(self):
        return float(np.linalg.norm(self.data.xpos[self.fl] - self.data.xpos[self.fr]))

    def perceive(self, body_qadr):
        """The robot's detector: object (x, y, yaw) with DECLARED noise."""
        p = self.data.qpos[body_qadr:body_qadr + 3].copy()
        qw, _, _, qz = self.data.qpos[body_qadr + 3:body_qadr + 7]
        yaw = 2 * np.arctan2(qz, qw)
        p[:2] += self.rng.normal(0, DET_SIG, 2)
        return np.array([p[0], p[1], yaw + self.rng.normal(0, 0.01)])

    def truth_xy(self, body):
        return self.data.xpos[body][:2].copy()

    # ---- resolved-rate IK to (x, y, z, yaw), gripper pointing down ----
    def servo(self, target, yaw, grip, secs, tick_cb=None, gain=4.0,
              vmax=0.5):
        m, d = self.model, self.data
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        # integrator: ctrl leads the plant so gravity droop cannot leave a
        # steady-state error. The lead PERSISTS across servo calls: resetting
        # it to qpos at every phase boundary snapped the arm backward by the
        # accumulated lead — a jerk that ejected well-held payloads at the
        # exact same trajectory phase every run (gate-caught).
        ctrl = getattr(self, "_ctrl_lead", None)
        if ctrl is None or np.max(np.abs(ctrl - d.qpos[:7])) > 0.3:
            ctrl = d.qpos[:7].copy()
        for i in range(int(secs / DT)):
            gp = self.grip_point()
            err = np.asarray(target(i * DT) if callable(target) else target) - gp
            mujoco.mj_jac(m, d, jacp, jacr, gp, self.hand)
            # FULL 6-DOF task: position + "point down at commanded yaw".
            # Position+yaw alone let the hand drift 50 deg off vertical and
            # the fingers closed above the cube — gate-caught.
            c, s = np.cos(yaw), np.sin(yaw)
            R_des = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]]).T
            R = d.xmat[self.hand].reshape(3, 3)
            e_rot = 0.5 * sum(np.cross(R[:, k], R_des[:, k]) for k in range(3))
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            v = np.concatenate([np.clip(gain * err, -vmax, vmax), 3.0 * e_rot])
            v[:3] *= min(1.0, (i + 1) * DT / 0.15)   # soft-start: a step to
            # full speed at phase start jerked heavy/large payloads out of
            # the grip (gate-caught)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), v)
            null = 0.3 * (self.home - d.qpos[:7])
            dq += null - J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), J @ null)
            ctrl = np.clip(ctrl + dq * DT, m.jnt_range[:7, 0] + 0.02,
                           m.jnt_range[:7, 1] - 0.02)
            d.ctrl[:7] = ctrl
            d.ctrl[7] = grip
            mujoco.mj_step(m, d)
            self._ctrl_lead = ctrl
            if tick_cb and tick_cb(i):     # a truthy return aborts the move
                return

    def grasped(self):
        # verified grasp: fingers stopped short of full close = something inside
        return 0.028 < self.finger_gap() < 0.075


# ---------------- the program: what ONE demo becomes ----------------
class OneShotProgram:
    """Declared port of l4_invariants semantics: segments anchored to the
    frames of the objects they touch. Offsets live in object frames; the
    world path of the demo is DISCARDED."""

    def __init__(self):
        self.grasp_off = None       # (dx, dy, dyaw) of grasp pose in cube frame
        self.grasp_z = None
        self.release_off = None     # in platform frame
        self.release_z = None

    @staticmethod
    def to_frame(anchor, world_xy, world_yaw):
        c, s = np.cos(-anchor[2]), np.sin(-anchor[2])
        d = world_xy - anchor[:2]
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1],
                         world_yaw - anchor[2]])

    @staticmethod
    def from_frame(anchor, off):
        c, s = np.cos(anchor[2]), np.sin(anchor[2])
        return (np.array([anchor[0] + c * off[0] - s * off[1],
                          anchor[1] + s * off[0] + c * off[1]]),
                anchor[2] + off[2])

    def learn(self, events):
        g = events["grasp"]         # (ee_xyz, ee_yaw, cube_pose_perceived)
        r = events["release"]       # (ee_xyz, ee_yaw, plat_pose_perceived)
        self.grasp_off = self.to_frame(g[2], g[0][:2], g[1])
        self.grasp_z = g[0][2]
        self.release_off = self.to_frame(r[2], r[0][:2], r[1])
        self.release_z = r[0][2]


def demonstrate(P, cam=None):
    """The 'human' drags the arm through the task once. The recorder keeps
    only sensor-side facts + perceived anchor poses AT the contact events."""
    return _demonstrate_at(P, cam, (0., 0.))


def _demonstrate_at(P, cam, release_xy):
    """Vary the teacher's aim while keeping the measured platform as anchor."""
    cube = P.perceive(P.cube_q)
    plat = P.perceive(P.plat_q)
    aim, _ = OneShotProgram.from_frame(plat, (*release_xy, 0.))
    events = {}
    cb = (lambda i: cam.tick(P)) if cam else None
    hover = np.array([cube[0], cube[1], 0.25])
    P.servo(hover, cube[2], 255, 1.6, cb)
    P.servo(np.array([cube[0], cube[1], 0.033]), cube[2], 255, 1.2, cb)
    P.servo(np.array([cube[0], cube[1], 0.033]), cube[2], 0, 0.8, cb)   # close
    if not P.grasped():
        raise AssertionError("demo grasp failed")
    events["grasp"] = (P.grip_point().copy(), P.hand_yaw(), cube)
    P.servo(np.array([cube[0], cube[1], 0.30]), cube[2], 0, 1.0, cb)
    P.servo(np.array([aim[0], aim[1], 0.30]), plat[2], 0, 1.6, cb)
    P.servo(np.array([aim[0], aim[1], 0.105]), plat[2], 0, 1.2, cb)
    events["release"] = (P.grip_point().copy(), P.hand_yaw(), plat)
    P.servo(np.array([aim[0], aim[1], 0.105]), plat[2], 255, 0.6, cb)  # open
    P.servo(np.array([aim[0], aim[1], 0.32]), plat[2], 255, 0.8, cb)
    prog = OneShotProgram()
    prog.learn(events)
    return prog


def execute(P, prog, cam=None, sabotage_at=None, live_plat=True):
    """Run the learned program in whatever scene exists NOW. The platform
    frame is re-perceived every servo call (live target)."""
    cb = (lambda i: cam.tick(P)) if cam else None
    cube = P.perceive(P.cube_q)
    gxy, gyaw = OneShotProgram.from_frame(cube, prog.grasp_off)
    P.servo(np.array([gxy[0], gxy[1], 0.25]), gyaw, 255, 1.8, cb)
    P.servo(np.array([gxy[0], gxy[1], prog.grasp_z]), gyaw, 255, 1.4, cb)
    P.servo(np.array([gxy[0], gxy[1], prog.grasp_z]), gyaw, 0, 0.8, cb)
    if not P.grasped():
        return False, "grasp not verified (finger gap says empty)"
    P.servo(np.array([gxy[0], gxy[1], 0.30]), gyaw, 0, 1.0, cb)

    state = {"i": 0}

    def live_target(_t):
        state["i"] += 1
        if sabotage_at is not None and state["i"] == sabotage_at:
            new = np.array(sabotage_at_pose)
            P.place_obj(P.plat_q, new, 0.012)
            mujoco.mj_forward(P.model, P.data)
        plat = P.perceive(P.plat_q) if live_plat else state.get("frozen")
        rxy, _ = OneShotProgram.from_frame(plat, prog.release_off)
        return np.array([rxy[0], rxy[1], 0.30])

    P.servo(live_target, 0.0, 0, 2.6, cb)
    plat = P.perceive(P.plat_q)
    rxy, ryaw = OneShotProgram.from_frame(plat, prog.release_off)
    P.servo(np.array([rxy[0], rxy[1], prog.release_z]), ryaw, 0, 1.4, cb)
    P.servo(np.array([rxy[0], rxy[1], prog.release_z]), ryaw, 255, 0.6, cb)
    P.servo(np.array([rxy[0], rxy[1], 0.32]), ryaw, 255, 1.0, cb)
    for _ in range(int(0.6 / DT)):
        mujoco.mj_step(P.model, P.data)
        if cb:
            cb(0)
    err = float(np.linalg.norm(P.truth_xy(P.cube) - P.truth_xy(P.plat)))
    on_top = abs(P.data.xpos[P.cube][2] - 0.047) < 0.02
    return (err < 0.05 and on_top), f"cube-platform xy err {err*1000:.0f} mm"


# ---------------- video ----------------
class Cam:
    def __init__(self, model, path):
        import imageio
        from PIL import ImageFont
        self.renderer = mujoco.Renderer(model, 720, 1280)
        self.writer = imageio.get_writer(path, fps=25, codec="libx264",
                                         quality=8, macro_block_size=1)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation = 155, -28
        self.cam.distance, self.cam.lookat = 1.9, [0.45, -0.05, 0.15]
        self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
        self.small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        self.title, self.sub = "", ""
        self.n = 0

    def tick(self, P, every=8):
        self.n += 1
        if self.n % every:
            return
        from PIL import Image, ImageDraw
        self.renderer.update_scene(P.data, self.cam)
        img = Image.fromarray(self.renderer.render())
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, 1280, 96], fill=(10, 10, 14, 200))
        d.text((24, 12), self.title, font=self.font, fill=(235, 235, 245))
        d.text((24, 58), self.sub, font=self.small, fill=(190, 195, 205))
        self.writer.append_data(np.asarray(img))

    def card(self, lines, secs=3.0):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (1280, 720), (12, 12, 16))
        d = ImageDraw.Draw(img)
        y = 250
        for i, ln in enumerate(lines):
            d.text((80, y), ln, font=self.font if i == 0 else self.small,
                   fill=(235, 235, 245) if i == 0 else (170, 175, 190))
            y += 64 if i == 0 else 40
        for _ in range(int(secs * 25)):
            self.writer.append_data(np.asarray(img))

    def close(self):
        self.writer.close()


sabotage_at_pose = (0.30, -0.42, 0.9)


def main():
    video = None
    if "--video" in sys.argv:
        k = sys.argv.index("--video")
        video = sys.argv[k + 1] if k + 1 < len(sys.argv) else "oneshot.mp4"

    P = Panda()
    cam = Cam(P.model, video) if video else None

    # ---------------- teach once ----------------
    if cam:
        cam.card(["ONE-SHOT TASK ACQUISITION — FRANKA PANDA",
                  "The arm is shown the task ONCE.",
                  "It records contact events and expresses them in the",
                  "FRAMES of the objects involved. The path is discarded."], 3.5)
        cam.title, cam.sub = "TEACHING — one demonstration", \
            "recorded: gripper events + object-frame offsets (detector noise 3 mm)"
    prog = demonstrate(P, cam)
    print(f"learned: grasp_off={np.round(prog.grasp_off,3)} "
          f"release_off={np.round(prog.release_off,3)}")

    # ---------------- P1: fully relocated + rotated ----------------
    P.reset(cube_xy_yaw=(0.30, 0.42, 0.7), plat_xy_yaw=(0.62, 0.12, -0.6), seed=1)
    if cam:
        cam.card(["THE SCENE IS DESTROYED AND REBUILT.",
                  "Cube: moved 41 cm, rotated 40 deg.",
                  "Platform: moved 46 cm, rotated 34 deg.",
                  "No new demonstration. No retraining."], 3.0)
        cam.title, cam.sub = "EXECUTING — same program, relocated scene", \
            "targets re-resolved from the objects' NEW frames"
    ok1, msg1 = execute(P, prog, cam)
    print(f"P1 relocated+rotated: {'OK' if ok1 else 'FAIL'} ({msg1})")

    # ---------------- P2: target moved mid-carry ----------------
    P.reset(cube_xy_yaw=(0.55, 0.25, 0.3), plat_xy_yaw=(0.55, -0.25, 0.2), seed=2)
    if cam:
        cam.card(["SABOTAGE: while the cube is IN THE AIR,",
                  "the platform is snatched 20 cm away."], 2.5)
        cam.title, cam.sub = "EXECUTING — target moved mid-carry", \
            "the place frame is re-perceived every tick: absorbed, not replanned"
    ok2, msg2 = execute(P, prog, cam, sabotage_at=400)
    print(f"P2 mid-carry sabotage: {'OK' if ok2 else 'FAIL'} ({msg2})")

    # ---------------- P3: relocation panel ----------------
    wins = 0
    rng = np.random.default_rng(77)
    results = []
    for s in range(5):
        cx = (0.30 + 0.35 * rng.random(), -0.35 + 0.7 * rng.random(),
              -1.0 + 2.0 * rng.random())
        px = (0.30 + 0.35 * rng.random(), -0.35 + 0.7 * rng.random(),
              -1.0 + 2.0 * rng.random())
        if np.hypot(cx[0] - px[0], cx[1] - px[1]) < 0.16:
            px = (px[0], px[1] - 0.22, px[2])
        P.reset(cube_xy_yaw=cx, plat_xy_yaw=px, seed=10 + s)
        ok, msg = execute(P, prog)
        wins += ok
        results.append(f"seed {s}: {'OK' if ok else 'FAIL'} ({msg})")
        print(f"P3 {results[-1]}")

    if cam:
        cam.card(["RESULT",
                  f"P1 relocated + rotated scene: {'PASS — ' + msg1 if ok1 else 'FAIL'}",
                  f"P2 target snatched mid-carry: {'PASS — ' + msg2 if ok2 else 'FAIL'}",
                  f"P3 random relocation panel: {wins}/5",
                  "",
                  "One demonstration. Zero retraining. Frames, not paths.",
                  "", "USK — Falsificationist Robotics"], 4.5)
        cam.close()
        print(f"video written: {video}")

    assert ok1 and ok2 and wins >= 4
    print("usk_oneshot_panda: OK — one demo, relocated execution, live re-anchoring")


if __name__ == "__main__":
    main()
