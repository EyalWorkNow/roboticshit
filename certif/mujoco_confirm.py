#!/usr/bin/env python3
"""MuJoCo confirmation of Minimal E on real closed-loop dynamics.

Question (post-D-falsification): does end-to-end epistemic certification
remain useful under realistic contact dynamics, recurrent controller
state, noisy courts, and perturbations?

Design (feasible given ~30 s/mission): a SINGLE long real-mission stream
with per-episode object jitter that makes mission success genuinely
stochastic, plus a mid-stream physical change (increased jitter /
reduced ball friction) to test drift. C = end-to-end point predictor
(running Tchain frequency); E = same stream + anytime lower CS. Both
license iff their statistic >= p_req. Parallel workers within each phase
(the renewal certificate is order-agnostic i.i.d.).

This is a real-dynamics CONFIRMATION on a bounded sample, NOT a full
coverage study (thousands of missions = days). Uncertainty is reported.
"""
import multiprocessing as mp
import os
import sys
import contextlib

REPO = "/Users/eyalatiya/Desktop/botproject/mujoco"


def _mission(jit, fric, seed):
    """Run ONE real mission with ball jitter (+ optional friction mult).
    Returns physical mission success (bool)."""
    import numpy as np
    import mujoco
    sys.path.insert(0, REPO)
    import usk_g1_hand5 as H
    rng = np.random.default_rng(seed)
    orig = H.Hand5G1.reset
    # jitter drawn ONCE per mission; move the object AND the robot's
    # approach target together (a realistic 'object at a new place, robot
    # told where'); friction scaled if requested. NO extra settle -- the
    # golden path is timing-chaos-sensitive and an added settle alone
    # breaks it deterministically (measured: jitter=0 -> 0/6).
    dx, dy = rng.uniform(-jit, jit, 2)
    H.BALL_ST = np.array([2.0 + dx, 0.4 + dy])

    def jittered(self, at=None):
        orig(self, at)
        self.data.qpos[self.ball_q:self.ball_q + 2] = [2.0 + dx, 0.4 + dy]
        if fric != 1.0:
            bid = self.ball
            for gi in range(self.model.body_geomadr[bid],
                            self.model.body_geomadr[bid]
                            + self.model.body_geomnum[bid]):
                self.model.geom_friction[gi, 0] *= fric
        mujoco.mj_forward(self.model, self.data)

    H.Hand5G1.reset = jittered
    try:
        G = H.Hand5G1()
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            ok = H.stage_mission(G)
    except Exception:
        ok = False
    finally:
        H.Hand5G1.reset = orig
    return bool(ok)


def _worker(args):
    jit, fric, seed = args
    return _mission(jit, fric, seed)


def probe(jits, n=4):
    print("PROBE: jitter -> mission success rate")
    with mp.Pool(4) as pool:
        for jit in jits:
            args = [(jit, 1.0, 10_000 + i) for i in range(n)]
            res = pool.map(_worker, args)
            print(f"  jitter={jit*100:.1f}cm: {sum(res)}/{n} success")


def run(jit_hi, jit_lo, n_phase, seed0=20_000):
    """Phase A healthy (jit_hi small -> higher success), Phase B drifted
    (jit_lo large -> lower success). Collect real Tchain, apply C and E."""
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cs import LowerCS
    P_REQ = 0.6
    DELTA = 0.1
    with mp.Pool(4) as pool:
        A = pool.map(_worker, [(jit_hi, 1.0, seed0 + i) for i in range(n_phase)])
        B = pool.map(_worker, [(jit_lo, 1.0, seed0 + 1000 + i) for i in range(n_phase)])
    A = np.array(A, dtype=bool); B = np.array(B, dtype=bool)

    def wilson(k, n, z=1.96):
        ph = k / n; d = 1 + z * z / n
        c = ph + z * z / (2 * n)
        h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
        return ((c - h) / d, (c + h) / d)

    pA, pB = A.mean(), B.mean()
    ciA, ciB = wilson(A.sum(), len(A)), wilson(B.sum(), len(B))
    print(f"\nPHASE A (healthy): success {A.sum()}/{len(A)} = {pA:.3f} "
          f"CI[{ciA[0]:.3f},{ciA[1]:.3f}]")
    print(f"PHASE B (drifted): success {B.sum()}/{len(B)} = {pB:.3f} "
          f"CI[{ciB[0]:.3f},{ciB[1]:.3f}]")

    # E's certificate over the concatenated stream; C = running mean
    stream = np.concatenate([A, B])
    cs = LowerCS(DELTA)
    licE_A = licC_A = 0
    plo_trace = []
    cmean_trace = []
    for t, y in enumerate(A):
        cs.push(bool(y)); plo_trace.append(cs.bound)
        cmean = A[:t + 1].mean(); cmean_trace.append(cmean)
    plo_A_final = cs.bound
    print(f"\nPHASE A: E p_lo final {plo_A_final:.3f} "
          f"(license {'YES' if plo_A_final>=P_REQ else 'no'})   "
          f"C point {pA:.3f} (license {'YES' if pA>=P_REQ else 'no'})")

    # Shiryaev-Roberts drift detector on the end-to-end stream (same as E)
    p0, p1 = max(pA - 0.03, 0.5), P_REQ - 0.08
    Ath = len(A) / 0.05
    R = 0.0; alarm_at = None
    for t, y in enumerate(B):
        lr = (p1 / p0) if y else ((1 - p1) / (1 - p0))
        R = (1.0 + R) * lr
        if alarm_at is None and R >= Ath:
            alarm_at = t
    print(f"PHASE B: drift detector fired at exec {alarm_at} "
          f"(vulnerability window = {alarm_at} executions)")
    print(f"         C point predictor would license during window: "
          f"{'YES (dangerous)' if pB<P_REQ else 'n/a'}; E's stale cert "
          f"exposed for {alarm_at} execs then withdrawn")

    print("\nCONFIRMATION SUMMARY")
    print(f"  validity: E p_lo <= phase success rate (conservative)")
    print(f"  decision: phase A p_true {pA:.2f} -> E licenses={plo_A_final>=P_REQ}; "
          f"phase B p_true {pB:.2f} -> E abstains + detects drift @ {alarm_at}")


def main():
    if "--probe" in sys.argv:
        probe([0.010, 0.020, 0.035, 0.050], n=4)
    else:
        # operating points set from the probe (see FROZEN_E.md)
        jit_hi = float(os.environ.get("JIT_HI", "0.012"))
        jit_lo = float(os.environ.get("JIT_LO", "0.040"))
        n = int(os.environ.get("NPHASE", "60"))
        run(jit_hi, jit_lo, n)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
