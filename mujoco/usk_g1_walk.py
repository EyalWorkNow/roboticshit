#!/usr/bin/env python3
"""WALKING G1 — a pretrained locomotion policy wrapped by USK.

The architecture practicing what it preaches: locomotion is the one
subsystem we do NOT build deterministically — it is a FOREIGN POLICY
(Unitree's official pretrained RL controller, TorchScript, 47 obs -> 12
leg actions at 50 Hz) running under USK supervision, exactly the
wrapped-policy pattern the Safety Shield was built for. USK decides
WHERE to walk and WHEN to stop; the policy decides how to move the legs.

Declared provenance: deploy/pre_train/g1/motion.pt from
github.com/unitreerobotics/unitree_rl_gym (BSD-3), trained by Unitree on
a 12-DOF legs-only G1. Here it drives the FULL menagerie G1 with arms
and dexterous hands held by position servos — a body it was never
trained on (different upper-body mass distribution). Whether it survives
that transfer is measured, not assumed.
"""
import os
import numpy as np
import mujoco
import torch
torch.set_num_threads(1)   # multi-thread reductions reorder float sums -> replay divergence (gate-caught)

HERE = os.path.dirname(os.path.abspath(__file__))
RLROOT = os.path.join(HERE, "..", "external", "unitree_rl_gym")

LEG_ORDER = ["left_hip_pitch_joint", "left_hip_roll_joint",
             "left_hip_yaw_joint", "left_knee_joint",
             "left_ankle_pitch_joint", "left_ankle_roll_joint",
             "right_hip_pitch_joint", "right_hip_roll_joint",
             "right_hip_yaw_joint", "right_knee_joint",
             "right_ankle_pitch_joint", "right_ankle_roll_joint"]
KPS = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=np.float64)
KDS = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=np.float64)
DEFAULT = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2, dtype=np.float64)
CMD_SCALE = np.array([2.0, 2.0, 0.25])


def gravity_ori(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)])


class Walker:
    """Wraps the foreign policy on ANY G1 mujoco model that has the 12
    leg joints by name. Leg actuators are converted to raw torque; every
    other actuator keeps its position servo and a commanded hold."""

    def __init__(self, model, data):
        self.m, self.d = model, data
        m = model
        self.policy = torch.jit.load(
            os.path.join(RLROOT, "deploy", "pre_train", "g1", "motion.pt"))
        # BURN IN the jit profiling executor: torch re-optimizes the
        # graph after the first calls and the numerics shift slightly —
        # bit-replay from a snapshot diverged at the FIRST policy tick
        # (gate-caught); after warmup the executor is stable
        with torch.no_grad():
            wz = torch.zeros(1, 47)
            for _ in range(64):
                self.policy(wz)
        self.leg_act = []
        self.leg_qadr = []
        self.leg_dadr = []
        self._orig = {}
        for jn in LEG_ORDER:
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            jid = m.actuator_trnid[aid, 0]
            self.leg_act.append(aid)
            self.leg_qadr.append(m.jnt_qposadr[jid])
            self.leg_dadr.append(m.jnt_dofadr[jid])
            self._orig[aid] = (m.actuator_gaintype[aid].copy() if hasattr(
                m.actuator_gaintype[aid], 'copy') else int(
                m.actuator_gaintype[aid]),
                int(m.actuator_biastype[aid]),
                m.actuator_gainprm[aid].copy(),
                m.actuator_biasprm[aid].copy(),
                m.actuator_ctrlrange[aid].copy())
        self.set_leg_mode("torque")

    def set_leg_mode(self, mode):
        """'torque': raw motors for the gait policy's PD. 'servo': the
        FACTORY position servos back — a hand-rolled stiff PD (kp 300) was
        far softer than the stock kp-500 servos the manipulation was
        proven on, and the legs buckled under arm reaction torque
        (gate-caught on the walking body)."""
        m = self.m
        for aid in self.leg_act:
            if mode == "torque":
                m.actuator_gaintype[aid] = mujoco.mjtGain.mjGAIN_FIXED
                m.actuator_biastype[aid] = mujoco.mjtBias.mjBIAS_NONE
                m.actuator_gainprm[aid, :] = 0
                m.actuator_gainprm[aid, 0] = 1.0
                m.actuator_biasprm[aid, :] = 0
                m.actuator_ctrlrange[aid] = [-150, 150]
            else:
                gt, bt, gp, bp, cr = self._orig[aid]
                m.actuator_gaintype[aid] = gt
                m.actuator_biastype[aid] = bt
                m.actuator_gainprm[aid] = gp
                m.actuator_biasprm[aid] = bp
                m.actuator_ctrlrange[aid] = cr
        self.action = np.zeros(12, dtype=np.float32)
        self.target = DEFAULT.copy()
        self.counter = 0
        self.cmd = np.zeros(3)             # vx, vy, wyaw (body frame)

    def leg_q(self):
        return np.array([self.d.qpos[a] for a in self.leg_qadr])

    def leg_dq(self):
        return np.array([self.d.qvel[a] for a in self.leg_dadr])

    def tick(self, freeze_phase=None):
        """Call every physics step BEFORE mj_step: writes leg torques.
        freeze_phase: hold the gait phase clock at this value — the
        policy then converges to a NEAR-STILL stance (foot travel
        2.9 cm vs ~9 cm marching, drift 0.00 at phase 0.0; measured).
        This is how the robot KNOWS WHEN TO STOP ITS LEGS."""
        self.counter += 1
        if self.counter % 10 == 0:         # 50 Hz policy
            obs = np.zeros(47, dtype=np.float32)
            obs[:3] = self.d.qvel[3:6] * 0.25
            obs[3:6] = gravity_ori(self.d.qpos[3:7])
            obs[6:9] = self.cmd * CMD_SCALE
            obs[9:21] = self.leg_q() - DEFAULT
            obs[21:33] = self.leg_dq() * 0.05
            obs[33:45] = self.action
            if freeze_phase is not None:
                ph = freeze_phase
            else:
                ph = (self.counter * self.m.opt.timestep) % 0.8 / 0.8
            obs[45] = np.sin(2 * np.pi * ph)
            obs[46] = np.cos(2 * np.pi * ph)
            with torch.no_grad():
                self.action = self.policy(
                    torch.from_numpy(obs).unsqueeze(0)).numpy().squeeze()
            self.target = self.action * 0.25 + DEFAULT
        tau = (self.target - self.leg_q()) * KPS - KDS * self.leg_dq()
        for k, a in enumerate(self.leg_act):
            self.d.ctrl[a] = float(np.clip(tau[k], -150, 150))


def base_yaw(d):
    qw, qx, qy, qz = d.qpos[3:7]
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


class Navigator:
    """USK's deterministic navigation ON TOP of the foreign gait policy:
    it only writes the policy's command vector (vx, vy, wyaw) — walk to a
    waypoint, face a heading, stop. The legs belong to the policy; the
    DECISIONS belong to us."""

    def __init__(self, walker):
        self.W = walker

    def goto(self, m, d, goal_xy, hold, secs=30.0, arrive=0.25,
             face=None, cb=None):
        for i in range(int(secs / m.opt.timestep)):
            dx = goal_xy[0] - d.qpos[0]
            dy = goal_xy[1] - d.qpos[1]
            dist = np.hypot(dx, dy)
            yaw = base_yaw(d)
            if dist < arrive:
                want = face if face is not None else yaw
            else:
                want = np.arctan2(dy, dx)
            dyaw = (want - yaw + np.pi) % (2 * np.pi) - np.pi
            if dist < arrive and abs(dyaw) < 0.15:
                self.W.cmd[:] = 0
                break
            cap = getattr(self, "vx_cap", 0.6)
            # walk WHILE turning (curved path) and with real yaw authority:
            # an asymmetric carried load adds a constant yaw drift, and a
            # controller that freezes vx until aligned + caps wyaw at 0.6
            # orbited the goal forever (gate-caught: 2.17 m error after
            # 45 s of 'walking')
            vx = np.clip(0.9 * dist, 0.0, cap) if abs(dyaw) < 1.0 else 0.12
            self.W.cmd[:] = [vx, 0.0, np.clip(1.6 * dyaw, -1.0, 1.0)]
            for a, q in hold.items():
                d.ctrl[a] = q
            self.W.tick()
            mujoco.mj_step(m, d)
            if cb:
                cb(i)
        # settle marching-in-place briefly at cmd 0
        return self._settle(m, d, hold, cb, goal_xy)

    def strafe_to(self, m, d, goal_xy, hold, secs=60.0, arrive=0.20,
                  cb=None, cap=0.3):
        """HOLONOMIC approach for carrying: command body-frame (vx, vy)
        toward the goal with NO turning — an in-place turn under an
        asymmetric carried load stalls chaotically (70 s, zero progress,
        gate-caught); the policy strafes happily."""
        for i in range(int(secs / m.opt.timestep)):
            dx = goal_xy[0] - d.qpos[0]
            dy = goal_xy[1] - d.qpos[1]
            if np.hypot(dx, dy) < arrive:
                break
            yaw = base_yaw(d)
            c, sn = np.cos(-yaw), np.sin(-yaw)
            bx = c * dx - sn * dy
            by = sn * dx + c * dy
            v = np.clip(np.array([0.8 * bx, 0.8 * by]), -cap, cap)
            self.W.cmd[:] = [v[0], v[1], np.clip(-0.6 * yaw, -0.4, 0.4)]
            for a, q in hold.items():
                d.ctrl[a] = q
            self.W.tick()
            mujoco.mj_step(m, d)
            if cb:
                cb(i)
        return self._settle(m, d, hold, cb, goal_xy)

    def _settle(self, m, d, hold, cb, goal_xy):
        self.W.cmd[:] = 0
        for i in range(int(1.0 / m.opt.timestep)):
            for a, q in hold.items():
                d.ctrl[a] = q
            self.W.tick()
            mujoco.mj_step(m, d)
            if cb:
                cb(i)
        return float(np.hypot(goal_xy[0] - d.qpos[0],
                              goal_xy[1] - d.qpos[1]))


def main():
    xml = os.path.join(HERE, "mujoco_menagerie", "unitree_g1",
                       "scene_with_hands.xml")
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    m.opt.timestep = 0.002
    mujoco.mj_resetDataKeyframe(m, d, 0)
    # hold every non-leg actuator at the keyframe posture
    W = Walker(m, d)
    hold = {}
    for i in range(m.nu):
        if i not in W.leg_act:
            j = m.actuator_trnid[i, 0]
            hold[i] = d.qpos[m.jnt_qposadr[j]]
    # seed legs at the policy's default stance
    for adr, q in zip(W.leg_qadr, DEFAULT):
        d.qpos[adr] = q
    mujoco.mj_forward(m, d)

    nav = Navigator(W)
    for goal in [(2.0, 0.0), (2.0, -1.5), (0.0, -1.5)]:
        err = nav.goto(m, d, goal, hold)
        print(f"waypoint {goal}: arrived within {err:.2f} m, height "
              f"{d.qpos[2]:.2f}, upright {d.qpos[2] > 0.55}")


if __name__ == "__main__":
    main()
