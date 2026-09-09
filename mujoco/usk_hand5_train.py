#!/usr/bin/env python3
"""SELF-CURRICULUM TRAINER for the five-finger humanoid mission tail.

'Training', the USK way: no gradients, no reward hacking — a parameter
search over the retake/drop primitives where every candidate is judged
by the mission's own gates and ONLY a full-tail pass is adopted. The
enabling discovery: the pretrained gait policy is an LSTM (hidden/cell
state mutated every call) — snapshotting mjData + policy memory makes
every trial a bit-identical replay, so the search is over PARAMETERS,
not over luck.

Reports (the honest numbers the user asked for):
  - time to LEARN: trials + simulated seconds + wall seconds until the
    first candidate passes the full tail, then verified twice more
  - time to EXECUTE: simulated seconds for the learned full mission
"""
import sys
import time
import numpy as np
import mujoco  # noqa: F401
sys.path.insert(0, "/Users/eyalatiya/Desktop/botproject/mujoco")
import usk_g1_hand5 as H


def proven_segment(G, ball_at=None):
    """Run the deterministic proven segment: run, grasp, waiter-carry,
    place in the box, verified open-hand release. Returns res_empty."""
    G.reset()
    if ball_at is not None:
        G.data.qpos[G.ball_q:G.ball_q+2] = ball_at
        import mujoco as _mj
        _mj.mj_forward(G.model, G.data)
        G.settle(0.3)
    res_empty = H.stage_cal(G, loud=False)
    H.walk_run(G, H.BALL_ST)
    ok = H.grasp_ball(G, res_empty) and H.flip_up(G)
    if not ok:
        print("SEGMENT: grasp failed on this task — deeper retraining "
              "needed (declared)"); sys.exit(1)
    c, p = H.deliver(G, H.BOX_ST, floor_z=0.758)
    if not (c and p):
        print("SEGMENT: box placement failed on this task — deeper "
              "retraining needed (declared)"); sys.exit(1)
    G.set_hand(0.35, 0.4)
    G.servo(G.grasp_pos() + np.array([0, 0, 0.12]), 1.5, vmax=0.12)
    H._unanchor(G)
    return res_empty


def tail(G):
    """The trainee: the MISSION's own leg 3+4 (retake, pure-strafe
    carry, lower, pour). Scored by the mission's own courts."""
    took = H.retake(G, H.BOX_ST)
    if not took:
        return False, False, G.data.qpos[2] > 0.6
    import usk_g1_walk as WK
    def pure_strafe(goal_xy, secs, cap=0.07, arrive=0.06):
        d = G.data
        for _ in range(int(secs / H.DT)):
            dx = goal_xy[0] - d.qpos[0]; dy = goal_xy[1] - d.qpos[1]
            if np.hypot(dx, dy) < arrive: break
            yaw = WK.base_yaw(d)
            c, sn = np.cos(-yaw), np.sin(-yaw)
            v = np.clip(np.array([0.8*(c*dx-sn*dy), 0.8*(sn*dx+c*dy)]),
                        -cap, cap)
            G.W.cmd[:] = [v[0], v[1], 0.0]
            for a, q in G.hold.items(): d.ctrl[a] = q
            G.W.tick(); mujoco.mj_step(G.model, d)
        G.W.cmd[:] = 0
        G.settle(0.8)
    lost = False
    for hop in range(3):
        b = G.ball_pos()
        off = H.CARTON_ST - b[:2]
        if np.linalg.norm(off) < 0.05: break
        tgt = G.data.qpos[:2] + off * min(1.0, 0.5 + 0.5*hop)
        pure_strafe(tgt, 12.0)
        b = G.ball_pos()
        if np.linalg.norm(b - G.cage_pos()) > 0.15 or b[2] < 0.75:
            lost = True; break
    if lost:
        return True, False, G.data.qpos[2] > 0.6
    G.anchor = G.data.qpos[:2].copy()
    for _ in range(2):
        dz = (0.758 + 0.075) - G.ball_pos()[2]
        if abs(dz) < 0.03: break
        G.servo(G.grasp_pos() + np.array([0, 0, dz]), 3.0, vmax=0.06,
                orient="up", null_q=[-0.8, -0.52, 1.36, -0.25, 1.53, 1.0, 1.61])
    G.set_hand(0.2, 0.6)
    G.servo(G.grasp_pos(), 2.5, orient="tilt", vmax=0.10)
    G.settle(0.8)
    inc = H.ball_in(G, H.CARTON_ST, floor_z=0.758)
    H._unanchor(G)
    return True, inc, G.data.qpos[2] > 0.6


def segment_from(G, res_empty):
    """Walk + grasp + carry + place (the front half), returns ok."""
    H.walk_run(G, H.BALL_ST)
    ok = H.grasp_ball(G, res_empty) and H.flip_up(G)
    if not ok:
        return False
    c, p = H.deliver(G, H.BOX_ST, floor_z=0.758)
    if not (c and p):
        return False
    G.set_hand(0.35, 0.4)
    G.servo(G.grasp_pos() + np.array([0, 0, 0.12]), 1.5, vmax=0.12)
    H._unanchor(G)
    return True


def main():
    ball_at = None
    if "--ball" in sys.argv:
        k = sys.argv.index("--ball")
        ball_at = (float(sys.argv[k+1]), float(sys.argv[k+2]))
        print(f"NEW TASK: ball relocated to {ball_at}")
    wall0 = time.time()
    G = H.Hand5G1()
    G.reset()
    if ball_at is not None:
        G.data.qpos[G.ball_q:G.ball_q+2] = ball_at
        mujoco.mj_forward(G.model, G.data)
        G.settle(0.3)
        H.BALL_ST = np.array(ball_at)
    res_empty = H.stage_cal(G, loud=False)
    snap0 = G.snapshot()

    # ---- PHASE 1: learn the front half (approach stance + hover) ----
    trials1 = 0
    sim1 = 0.0
    front_ok = False
    p1_cands = []
    for d_off in [(0.0, 0.0), (-0.02, 0.0), (0.02, 0.0), (0.0, -0.02),
                  (0.0, 0.02)]:
        for roll in [1.5, 1.3, 1.7]:
            for pre in [1.15, 1.1]:
                p1_cands.append((d_off, roll, pre))
    for d_off, roll, pre in p1_cands:
        trials1 += 1
        H.APPROACH_OFF = (-0.30 + d_off[0], 0.10 + d_off[1])
        H.FLIP_P.update(dict(roll=roll, pre=pre))
        G.restore(snap0)
        t0 = G.data.time
        ok = segment_from(G, res_empty)
        sim1 += G.data.time - t0
        print(f"P1 trial {trials1}: off {H.APPROACH_OFF} roll={roll} "
              f"pre={pre} -> {'OK' if ok else 'fail'}")
        if ok:
            front_ok = True
            break
    if not front_ok:
        print("PHASE 1: no stance mastered the front half — declared "
              "open for this task")
        return
    snap1 = G.snapshot()

    # ---- PHASE 2: learn the tail (retake + carton) ----
    trials2 = 0
    sim2 = 0.0
    adopted = None
    cands = []
    for stance in [(-0.33, 0.13), (-0.31, 0.15), (-0.35, 0.13),
                   (-0.33, 0.15), (-0.31, 0.13), (-0.29, 0.15)]:
        for bend in [0.35, 0.40, 0.32, 0.45]:
            for roll in [1.3, 1.5, 1.7]:
                for rot in [0.22, 0.18]:
                    cands.append(dict(stance=stance, bend=bend, rot=rot,
                                      dvmax=0.10, close=1.6, roll=roll))
    for cand in cands:
        trials2 += 1
        H.FLIP_P['roll'] = cand.pop('roll') if 'roll' in cand else 1.5
        H.RETAKE_P.update(cand)
        G.restore(snap1)
        t0 = G.data.time
        took, inc, up = tail(G)
        sim2 += G.data.time - t0
        print(f"P2 trial {trials2}: {cand['stance']} bend={cand['bend']}"
              f" roll={H.FLIP_P['roll']}"
              f" -> retake={took} carton={inc} upright={up}")
        if took and inc and up:
            adopted = dict(cand)
            break
    if adopted is None:
        print("PHASE 2: tail not mastered — declared open for this task")
        return
    wins = 0
    for v in range(2):
        G.restore(snap1)
        took, inc, up = tail(G)
        wins += took and inc and up
    learn_wall = time.time() - wall0
    print(f"\n=== LEARNED (task {'B' if ball_at else 'A'}) ===")
    print(f"front-half: {trials1} trials, {sim1:.0f} sim s | tail: "
          f"{trials2} trials, {sim2:.0f} sim s | verify {wins}/2")
    print(f"TOTAL time to learn: {trials1+trials2} evidence-gated "
          f"trials, {sim1+sim2:.0f} simulated s of practice, "
          f"{learn_wall:.0f} wall s")
    print(f"adopted: APPROACH_OFF={H.APPROACH_OFF}  RETAKE_P={adopted}")
    # END-TO-END: replay the WHOLE mission fresh (no snapshots) with
    # the adopted parameters — the only verdict that counts
    G3 = H.Hand5G1()
    G3.reset()
    if ball_at is not None:
        G3.data.qpos[G3.ball_q:G3.ball_q+2] = ball_at
        mujoco.mj_forward(G3.model, G3.data)
        G3.settle(0.3)
    r3 = H.stage_cal(G3, loud=False)
    e2e = segment_from(G3, r3)
    if e2e:
        took, inc, up = tail(G3)
        e2e = took and inc and up
    print(f"END-TO-END fresh replay: {'PERFECT' if e2e else 'diverged'}"
          f" ({G3.data.time:.0f} sim-s)")


if __name__ == "__main__":
    main()
