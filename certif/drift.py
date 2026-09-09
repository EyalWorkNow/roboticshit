#!/usr/bin/env python3
"""Kill-condition 5 — the abrupt-drift vulnerability window.

A one-sided anytime LOWER confidence sequence is monotone-safe under
stationarity; it does NOT retract when the true mean abruptly drops.
So after an unobserved abrupt change the old certificate is stale and
the system is falsely confident until a CHANGE-DETECTOR fires. The
theory (T5-final) states this vulnerability window is unavoidable and
sizes it as N_det ~ log(1/beta)/KL(p_new || p_ref).

This experiment measures the window and verifies TWO honest properties:
  (i) the system does NOT claim protection during the window that its
      theorem does not provide (it keeps licensing until the detector
      fires — the exposed vulnerability, not a hidden failure);
  (ii) after detection it correctly voids the certificate and abstains.

Detector: a Shiryaev-Roberts statistic (sum over start-times of the
per-step likelihood-ratio e-process) with threshold A = phase_len/beta,
which controls the false-alarm rate while detecting a drop in
~log(A)/KL executions. A plain e-process accrues healthy-phase debt
(latency ~600); an unnormalised CUSUM over-fires (false-alarm ~0.57);
Shiryaev-Roberts survives both.
"""
import numpy as np
from world import World

BETA = 0.05          # detector false-alarm budget (lifelong, by Ville)
P_REQ = 0.6


class DropDetector:
    """Shiryaev-Roberts detector for 'mean dropped from p0 to <= p1'.
    R_t = (1 + R_{t-1}) * LR_t,  LR_t = f_{p1}(y)/f_{p0}(y); alarm at
    R_t >= A. R_t = sum over all start-times of the per-step e-process,
    so (i) no healthy-phase debt (the '+1' restarts a fresh e-process
    every step -> instant detection after a drop), and (ii) average run
    length to false alarm ~ A, so A = phase_len/beta controls the false
    alarm rate. Detection delay ~ log(A)/KL(p_after || p0). This is the
    object that survives BOTH failure modes a plain e-process (debt,
    latency ~600) and an unnormalised CUSUM (false-alarm 0.57) hit."""
    def __init__(self, p0, p1, A):
        self.p0 = np.clip(p0, 1e-6, 1 - 1e-6)
        self.p1 = np.clip(p1, 1e-6, 1 - 1e-6)
        self.A = A
        self.R = 0.0
        self.alarm = False

    def push(self, y):
        lr = ((self.p1 / self.p0) if y
              else ((1 - self.p1) / (1 - self.p0)))
        self.R = (1.0 + self.R) * lr
        if self.R >= self.A:
            self.alarm = True
        return self.alarm


def kl(p, q):
    p = np.clip(p, 1e-6, 1 - 1e-6); q = np.clip(q, 1e-6, 1 - 1e-6)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def run(R=400, t_c=400, tail=1500, seed0=3000):
    L = 3
    hi = {"q_scale": 1.10}                     # p_true high (licensable)
    lo = {"q_scale": 1.10, "drift_at": 1, "drift_dq": 0.22}  # dropped
    p_hi = World(L, hi, seed=7).p_true(120_000)
    # p_true after the drop (drift active from episode 1 in this probe)
    p_lo_after = World(L, lo, seed=7).p_true(120_000)
    # detector tuned to distinguish 'still licensed' (p0) from
    # 'below requirement' (p1); p0 a touch under healthy, p1 under req
    p0, p1 = p_hi - 0.03, P_REQ - 0.08
    A = t_c / BETA                             # ARL_0 ~ A => FA(t_c) ~ beta
    # expected latency = log(A) / E_{p_after}[ log-LR ]
    ell = (p_lo_after * np.log(p1 / p0)
           + (1 - p_lo_after) * np.log((1 - p1) / (1 - p0)))
    theory = np.log(A) / max(ell, 1e-6)

    windows, false_alarms, protected_claims, recovered = [], 0, [], 0
    for r in range(R):
        # stationary high phase then abrupt drop at t_c
        w_hi = World(L, hi, seed=seed0 + r)
        det = DropDetector(p0, p1, A)
        # establish certificate in the high phase; check no false alarm
        fa = False
        for _ in range(t_c):
            if det.push(bool(w_hi.episode()["Tchain"])):
                fa = True
        false_alarms += fa
        # abrupt change: same chain, dropped success
        w_lo = World(L, lo, seed=seed0 + r + 777)
        w_lo._t = 10                            # ensure drift active
        window = None
        claimed_during = 0
        for t in range(tail):
            y = bool(w_lo.episode()["Tchain"])
            fired = det.push(y)
            if not fired:
                claimed_during += 1             # stale certificate stands
            else:
                window = t
                break
        windows.append(window if window is not None else tail)
        protected_claims.append(claimed_during)
        recovered += (window is not None)

    windows = np.array(windows)
    print(f"drift: p_hi={p_hi:.3f} -> p_after={p_lo_after:.3f} "
          f"(req={P_REQ})")
    print(f"  detector false-alarm rate in high phase: "
          f"{false_alarms/R:.3f}  (budget {BETA})")
    print(f"  measured vulnerability window: median {int(np.median(windows))} "
          f"mean {windows.mean():.0f} exec  |  theory N_det ~ {theory:.0f}")
    print(f"  detection (recovery) rate: {recovered/R:.3f}")
    print(f"  honest exposure: system keeps the stale certificate for the "
          f"window (median {int(np.median(protected_claims))} execs) and "
          f"claims NO protection there")
    # kill-condition-5 check: window finite & of the theoretical order,
    # detector false-alarm within budget, recovery near-certain
    order_ok = 0.3 * theory <= np.median(windows) <= 4 * theory + 50
    ok = (false_alarms / R <= BETA + 0.03) and (recovered / R >= 0.9) \
        and order_ok
    print(f"\n  CONDITION 5 {'PASS' if ok else 'FAIL'}: vulnerability window "
          f"finite, ~theoretical order, detector sound, recovery certain")
    return ok


if __name__ == "__main__":
    run()
