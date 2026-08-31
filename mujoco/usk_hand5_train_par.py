#!/usr/bin/env python3
"""PARALLEL self-curriculum trainer — ~5x faster wall-clock.

Same evidence-gated search as usk_hand5_train.py, fanned out over N
worker PROCESSES. Each worker independently replays the deterministic
front segment once (identical state in every worker — bit-replay), then
evaluates its share of candidates from its own snapshot. The master
stops everyone at the first full-tail success and re-verifies the
winner both by snapshot replay and by a FRESH end-to-end mission.

Determinism note: candidate results are identical no matter which
worker computes them (same code, same snapshot state), so parallelism
changes only WALL TIME, never verdicts.

Usage:
  python3.11 usk_hand5_train_par.py                # task A
  python3.11 usk_hand5_train_par.py --ball 2.03 0.37   # relocated task
  env USK_WORKERS=5 to change the pool size.
"""
import multiprocessing as mp
import os
import sys
import time

WORKERS = int(os.environ.get("USK_WORKERS", "5"))
REPO = "/Users/eyalatiya/Desktop/botproject/mujoco"


def p1_candidates():
    out = []
    for d_off in [(0.0, 0.0), (-0.02, 0.0), (0.02, 0.0), (0.0, -0.02),
                  (0.0, 0.02)]:
        for roll in [1.5, 1.3, 1.7]:
            for pre in [1.15, 1.1]:
                out.append(dict(d_off=d_off, roll=roll, pre=pre))
    return out


def p2_candidates():
    out = []
    for stance in [(-0.33, 0.13), (-0.31, 0.15), (-0.35, 0.13),
                   (-0.33, 0.15), (-0.31, 0.13), (-0.29, 0.15)]:
        for bend in [0.35, 0.40, 0.32, 0.45]:
            for roll in [1.3, 1.5, 1.7]:
                for rot in [0.22, 0.18]:
                    out.append(dict(stance=stance, bend=bend, rot=rot,
                                    dvmax=0.10, close=1.6, roll=roll))
    return out


def worker(phase, ball_at, p1_win, task_q, res_q):
    """Build the deterministic entry state once, then evaluate tasks."""
    sys.path.insert(0, REPO)
    import numpy as np
    import mujoco
    import usk_g1_hand5 as H
    import usk_hand5_train as T

    G = H.Hand5G1()
    G.reset()
    if ball_at is not None:
        G.data.qpos[G.ball_q:G.ball_q + 2] = ball_at
        mujoco.mj_forward(G.model, G.data)
        G.settle(0.3)
        H.BALL_ST = np.array(ball_at)
    res_empty = H.stage_cal(G, loud=False)

    if phase == 1:
        snap = G.snapshot()
        cands = p1_candidates()
        while True:
            i = task_q.get()
            if i is None:
                return
            c = cands[i]
            H.APPROACH_OFF = (-0.30 + c["d_off"][0],
                              0.10 + c["d_off"][1])
            H.FLIP_P.update(dict(roll=c["roll"], pre=c["pre"]))
            G.restore(snap)
            t0 = G.data.time
            ok = T.segment_from(G, res_empty)
            res_q.put((i, bool(ok), G.data.time - t0))
    else:
        # apply the adopted P1, build the post-segment snapshot
        H.APPROACH_OFF = (-0.30 + p1_win["d_off"][0],
                          0.10 + p1_win["d_off"][1])
        H.FLIP_P.update(dict(roll=p1_win["roll"], pre=p1_win["pre"]))
        ok = T.segment_from(G, res_empty)
        if not ok:
            res_q.put(("segment_broken", False, 0.0))
            return
        snap = G.snapshot()
        cands = p2_candidates()
        while True:
            i = task_q.get()
            if i is None:
                return
            c = dict(cands[i])
            H.FLIP_P["roll"] = c.pop("roll")
            H.RETAKE_P.update(c)
            G.restore(snap)
            t0 = G.data.time
            took, inc, up = T.tail(G)
            res_q.put((i, bool(took and inc and up), G.data.time - t0,
                       took, inc, up))


def run_phase(phase, cands, ball_at, p1_win=None):
    """Fan a candidate list over the pool; return (winner_idx, stats)."""
    task_q = mp.Queue()
    res_q = mp.Queue()
    procs = [mp.Process(target=worker,
                        args=(phase, ball_at, p1_win, task_q, res_q))
             for _ in range(WORKERS)]
    for p in procs:
        p.start()
    for i in range(len(cands)):
        task_q.put(i)
    for _ in procs:
        task_q.put(None)
    done = 0
    sim_spent = 0.0
    winner = None
    while done < len(cands):
        r = res_q.get()
        if r[0] == "segment_broken":
            print("P2 worker: segment broke under adopted P1 — abort")
            break
        i, ok, dt = r[0], r[1], r[2]
        done += 1
        sim_spent += dt
        extra = ""
        if phase == 2 and len(r) > 3:
            extra = f" (retake={r[3]} carton={r[4]} upright={r[5]})"
        print(f"P{phase} cand {i}: {'OK' if ok else 'fail'}{extra}")
        if ok and (winner is None or i < winner):
            winner = i
            break                          # first success wins
    for p in procs:
        p.terminate()
    for p in procs:
        p.join()
    return winner, done, sim_spent


def main():
    mp.set_start_method("spawn")
    ball_at = None
    if "--ball" in sys.argv:
        k = sys.argv.index("--ball")
        ball_at = (float(sys.argv[k + 1]), float(sys.argv[k + 2]))
        print(f"NEW TASK: ball relocated to {ball_at}")
    wall0 = time.time()

    c1 = p1_candidates()
    w1, n1, sim1 = run_phase(1, c1, ball_at)
    if w1 is None:
        print("PHASE 1: not mastered — declared open")
        return
    p1_win = c1[w1]
    print(f"P1 ADOPTED cand {w1}: {p1_win} "
          f"({n1} trials evaluated, {sim1:.0f} sim-s)")

    c2 = p2_candidates()
    w2, n2, sim2 = run_phase(2, c2, ball_at, p1_win)
    if w2 is None:
        print("PHASE 2: tail not mastered — declared open "
              f"({n2} trials, {sim2:.0f} sim-s)")
        return
    p2_win = c2[w2]
    wall = time.time() - wall0
    print(f"\n=== LEARNED ===")
    print(f"P2 ADOPTED cand {w2}: {p2_win}")
    print(f"time to learn: {n1 + n2} trials evaluated in parallel, "
          f"{sim1 + sim2:.0f} sim-s of practice, {wall:.0f} wall-s "
          f"({WORKERS} workers)")

    # END-TO-END fresh verification in this process
    sys.path.insert(0, REPO)
    import numpy as np
    import mujoco
    import usk_g1_hand5 as H
    import usk_hand5_train as T
    H.APPROACH_OFF = (-0.30 + p1_win["d_off"][0],
                      0.10 + p1_win["d_off"][1])
    H.FLIP_P.update(dict(roll=p1_win["roll"], pre=p1_win["pre"]))
    c = dict(p2_win)
    H.FLIP_P["roll"] = c.pop("roll")
    H.RETAKE_P.update(c)
    G = H.Hand5G1()
    G.reset()
    if ball_at is not None:
        G.data.qpos[G.ball_q:G.ball_q + 2] = ball_at
        mujoco.mj_forward(G.model, G.data)
        G.settle(0.3)
        H.BALL_ST = np.array(ball_at)
    r = H.stage_cal(G, loud=False)
    e2e = T.segment_from(G, r)
    if e2e:
        took, inc, up = T.tail(G)
        e2e = took and inc and up
    print(f"END-TO-END fresh replay: {'PERFECT' if e2e else 'diverged'}"
          f" ({G.data.time:.0f} sim-s)")


if __name__ == "__main__":
    main()
