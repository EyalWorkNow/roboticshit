#!/usr/bin/env python3
"""USK x NVIDIA ISAAC LAB — cross-engine validation bridge (stage 1).

Runs the SAME wrapped locomotion stack that USK proved in MuJoCo —
Unitree's pretrained motion.pt (an LSTM: hidden/cell state mutate every
call) under USK's deterministic Navigator — inside NVIDIA Isaac Lab
(PhysX). motion.pt was originally TRAINED in Isaac Gym, so this is the
policy coming home; what is being validated cross-engine is USK's
wrapper: command governance, waypoint navigation, gate verdicts.

HONESTY HEADER
  - Authored on an Apple-Silicon Mac where Isaac cannot run (NVIDIA RTX
    GPU + Linux/Windows required). This script is UNTESTED-BY-AUTHOR and
    is delivered as a port package: run it on an NVIDIA machine and the
    gates below judge it there. Expect first-run API friction; the
    structure mirrors the proven mujoco/usk_g1_walk.py line for line.
  - Stage 1 scope: locomotion + navigation only. The five-finger
    Shadow-Hand composition (MuJoCo <attach>) needs USD rigging in
    Isaac and is declared stage 2, not claimed here.

GATES (printed at the end, same style as the MuJoCo suites)
  I-W1  stands 3 s upright after spawn        (root z > 0.55)
  I-W2  walks 3 m forward under cmd           (>= 2.0 m in 8 s, upright)
  I-W3  Navigator 3-waypoint tour             (each within 0.35 m)
  I-W4  clean stop: quiet stance on arrival   (foot travel < 0.05 m/3 s
                                               with the frozen phase)

Run (on the NVIDIA machine, inside an Isaac Lab environment):
  ./isaaclab.sh -p usk_isaac_bridge.py --headless
  # or with rendering:
  ./isaaclab.sh -p usk_isaac_bridge.py

Requirements: Isaac Sim 4.2+ / Isaac Lab 2.x, torch, and this repo's
external/unitree_rl_gym/deploy/pre_train/g1/motion.pt copied beside the
script (or set MOTION_PT below).
"""
import argparse
import os

MOTION_PT = os.environ.get(
    "USK_MOTION_PT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "motion.pt"))

# ---------------------------------------------------------------- app
from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)   # reduction-order determinism (MuJoCo lesson)

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

# Isaac Lab ships official Unitree G1 configs; the minimal (no-hand)
# variant matches the 29-DOF body the policy expects.
try:
    from isaaclab_assets.robots.unitree import G1_MINIMAL_CFG as G1_CFG
except ImportError:  # older layout
    from isaaclab_assets.robots.unitree import G1_CFG  # type: ignore

# ------------------------------------------------- policy + constants
# EXACTLY the mapping proven in mujoco/usk_g1_walk.py
LEG_ORDER = ["left_hip_pitch_joint", "left_hip_roll_joint",
             "left_hip_yaw_joint", "left_knee_joint",
             "left_ankle_pitch_joint", "left_ankle_roll_joint",
             "right_hip_pitch_joint", "right_hip_roll_joint",
             "right_hip_yaw_joint", "right_knee_joint",
             "right_ankle_pitch_joint", "right_ankle_roll_joint"]
KPS = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=np.float32)
KDS = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=np.float32)
DEFAULT = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2, dtype=np.float32)
CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
DT = 0.002          # 500 Hz physics, policy every 10 steps (50 Hz)


def gravity_ori(quat_wxyz):
    qw, qx, qy, qz = quat_wxyz
    return np.array([2 * (-qz * qx + qw * qy),
                     -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)], dtype=np.float32)


def base_yaw(quat_wxyz):
    qw, qx, qy, qz = quat_wxyz
    return float(np.arctan2(2 * (qw * qz + qx * qy),
                            1 - 2 * (qy * qy + qz * qz)))


class Walker:
    """The same wrapper as MuJoCo's, on Isaac articulation buffers.
    Joint indices resolved BY NAME — Isaac orders joints breadth-first,
    never assume the MJCF order (gate-caught class of bug)."""

    def __init__(self, robot: Articulation):
        self.robot = robot
        self.policy = torch.jit.load(MOTION_PT)
        with torch.no_grad():              # jit burn-in (numerics shift
            wz = torch.zeros(1, 47)        # after first calls — measured)
            for _ in range(64):
                self.policy(wz)
        ids, names = robot.find_joints(LEG_ORDER, preserve_order=True)
        assert list(names) == LEG_ORDER, f"joint mapping broke: {names}"
        self.leg_ids = torch.tensor(ids, device=robot.device)
        self.action = np.zeros(12, dtype=np.float32)
        self.target = DEFAULT.copy()
        self.counter = 0
        self.cmd = np.zeros(3, dtype=np.float32)

    def tick(self, freeze_phase=None):
        """Write leg EFFORTS for one physics step (call before sim.step).
        freeze_phase=0.0 => near-still stance (the 'knows when to stop
        its legs' mode, measured in MuJoCo: 2.9 cm foot travel)."""
        r = self.robot
        self.counter += 1
        q = r.data.joint_pos[0, self.leg_ids].cpu().numpy()
        dq = r.data.joint_vel[0, self.leg_ids].cpu().numpy()
        if self.counter % 10 == 0:
            quat = r.data.root_quat_w[0].cpu().numpy()   # (w, x, y, z)
            ang = r.data.root_ang_vel_b[0].cpu().numpy()
            obs = np.zeros(47, dtype=np.float32)
            obs[:3] = ang * 0.25
            obs[3:6] = gravity_ori(quat)
            obs[6:9] = self.cmd * CMD_SCALE
            obs[9:21] = q - DEFAULT
            obs[21:33] = dq * 0.05
            obs[33:45] = self.action
            ph = (freeze_phase if freeze_phase is not None
                  else (self.counter * DT) % 0.8 / 0.8)
            obs[45] = np.sin(2 * np.pi * ph)
            obs[46] = np.cos(2 * np.pi * ph)
            with torch.no_grad():
                self.action = self.policy(
                    torch.from_numpy(obs).unsqueeze(0)).numpy().squeeze()
            self.target = self.action * 0.25 + DEFAULT
        tau = np.clip((self.target - q) * KPS - KDS * dq, -150, 150)
        efforts = torch.zeros(1, r.num_joints, device=r.device)
        efforts[0, self.leg_ids] = torch.from_numpy(tau).to(r.device)
        r.set_joint_effort_target(efforts)


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=DT, device=args.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/ground", ground)
    light = sim_utils.DistantLightCfg(intensity=3000.0)
    light.func("/World/light", light)

    robot_cfg = G1_CFG.replace(prim_path="/World/G1")
    # legs must accept raw efforts: zero the implicit PD so our wrapper
    # is the only leg controller (the factory-servo-vs-torque lesson)
    robot = Articulation(robot_cfg)
    sim.reset()
    leg_ids, _ = robot.find_joints(LEG_ORDER, preserve_order=True)
    robot.write_joint_stiffness_to_sim(0.0, joint_ids=leg_ids)
    robot.write_joint_damping_to_sim(0.0, joint_ids=leg_ids)

    W = Walker(robot)

    def step(freeze=None):
        W.tick(freeze_phase=freeze)
        robot.write_data_to_sim()
        sim.step()
        robot.update(DT)

    def root():
        return robot.data.root_pos_w[0].cpu().numpy()

    gates = []

    # I-W1: stand
    for _ in range(int(3 / DT)):
        step()
    gates.append(("I-W1 stand 3s", root()[2] > 0.55,
                  f"z {root()[2]:.2f}"))

    # I-W2: walk forward
    x0 = root()[0]
    W.cmd[:] = [0.6, 0, 0]
    for _ in range(int(8 / DT)):
        step()
    d = root()[0] - x0
    gates.append(("I-W2 walk 8s", d >= 2.0 and root()[2] > 0.55,
                  f"{d:.2f} m"))

    # I-W3: waypoint tour (goto logic from usk_g1_walk.Navigator)
    tour_ok = True
    for goal in [(2.0, 1.0), (0.5, 1.0), (0.0, 0.0)]:
        for _ in range(int(25 / DT)):
            p = root()
            quat = robot.data.root_quat_w[0].cpu().numpy()
            dx, dy = goal[0] - p[0], goal[1] - p[1]
            dist = float(np.hypot(dx, dy))
            yaw = base_yaw(quat)
            want = np.arctan2(dy, dx) if dist > 0.25 else yaw
            dyaw = (want - yaw + np.pi) % (2 * np.pi) - np.pi
            if dist < 0.25:
                W.cmd[:] = 0
                break
            vx = float(np.clip(0.9 * dist, 0, 0.6)) \
                if abs(dyaw) < 1.0 else 0.12
            W.cmd[:] = [vx, 0.0, float(np.clip(1.6 * dyaw, -1.0, 1.0))]
            step()
        p = root()
        err = float(np.hypot(goal[0] - p[0], goal[1] - p[1]))
        tour_ok = tour_ok and err < 0.35 and p[2] > 0.55
    gates.append(("I-W3 waypoint tour", tour_ok, f"last err {err:.2f}"))

    # I-W4: clean stop — frozen-phase quiet stance
    W.cmd[:] = 0
    foot_ids, _ = robot.find_joints(["left_ankle_roll_joint"],
                                    preserve_order=True)
    body_ids, _ = robot.find_bodies(["left_ankle_roll_link"],
                                    preserve_order=True)
    zmin, zmax = 9.0, -9.0
    for _ in range(int(3 / DT)):
        step(freeze=0.0)
        zf = float(robot.data.body_pos_w[0, body_ids[0], 2])
        zmin, zmax = min(zmin, zf), max(zmax, zf)
    gates.append(("I-W4 quiet stance", (zmax - zmin) < 0.05 and
                  root()[2] > 0.55, f"foot travel {zmax-zmin:.3f} m"))

    print("\n=== USK x ISAAC LAB — STAGE 1 GATES ===")
    for name, ok, info in gates:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {info}")
    print("declared stage 2 (not claimed): Shadow-Hand USD composition,"
          " manipulation suite port")
    simulation_app.close()


if __name__ == "__main__":
    main()
