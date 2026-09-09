#!/usr/bin/env python3
"""Corrected metric audit + boundary-usefulness for Minimal E.

Fixes the two reporting bugs the audit caught:
  A. There was NO physical-failure variable; 'false-trust' was mislabeled
     as 'actual failures'. Physical failure among LICENSED executions is
     1 - p_true (a legitimate outcome, NOT a certificate violation), and
     is reported separately from coverage violations and false-trust.
  B. The old 't_cert' = first TRANSIENT crossing of p_req on the
     non-monotone bound (which on a dangerous condition is a coverage
     breach), while 'license' = crossing at the END. Split into:
       t_bound   = first t with p_lo > 0,
       t_license = first t with p_lo >= p_req, CENSORED (NA) if never.
     Censored runs are counted, never averaged away.

Exactness note: under renewal the end-to-end certificate consumes only
Tchain, and Tchain ~ Bernoulli(p_true) i.i.d.; so E's p_lo behaviour is
simulated exactly from Bernoulli(p_true). The point predictor C needs the
full chain (stagewise Y), so C uses full simulation.
"""
import sys
import numpy as np
from world import World
from systems import MinimalE2E, OptionPSR
from cs import LowerCS

DELTA = 0.1
P_REQ = 0.6


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def p_true_ref(L, cfg, N=1_000_000):
    """Large-batch reference with its own uncertainty (Patch 2)."""
    s = 0
    w = World(L, cfg, seed=7)
    for _ in range(N):
        s += w.episode()["Tchain"]
    p = s / N
    se = np.sqrt(p * (1 - p) / N)
    return p, se


def boundary(p_true, se_pt, R=400, budget=60_000, seed0=8000):
    """E on Bernoulli(p_true) (exact for the renewal end-to-end cert).
    Reports availability + censored t_license + coverage w/ ambiguity."""
    lic = 0
    tlic, tbound = [], []
    breach_def = breach_amb = 0
    for r in range(R):
        rng = np.random.default_rng(seed0 + r)
        cs = LowerCS(DELTA)
        tb = tl = None
        maxplo = 0.0
        for t in range(budget):
            y = rng.random() < p_true
            b = cs.push(bool(y))
            maxplo = max(maxplo, b)
            if tb is None and b > 0:
                tb = t
            if tl is None and b >= P_REQ:
                tl = t
        if tl is not None:
            lic += 1; tlic.append(tl)
        if tb is not None:
            tbound.append(tb)
        # coverage: did p_lo ever exceed p_true? classify by pt-uncertainty
        if maxplo > p_true + 3 * se_pt:
            breach_def += 1
        elif maxplo > p_true - 3 * se_pt:
            breach_amb += 1
    med_tl = int(np.median(tlic)) if tlic else None
    cov = 1 - breach_def / R
    clo, chi = wilson(R - breach_def, R)
    cons = p_true - P_REQ
    print(f"  p_true={p_true:.4f}(+/-{se_pt:.4f})  margin={cons:+.3f}: "
          f"licensed {lic}/{R}={lic/R:.2f}  "
          f"t_license median {med_tl if med_tl else 'NA(censored)'}  "
          f"censored {R-lic}/{R}")
    print(f"      coverage: definite-breach {breach_def}/{R} "
          f"(cov {cov:.3f} [{clo:.3f},{chi:.3f}]) ; ambiguous {breach_amb}")
    return dict(p_true=p_true, lic=lic / R, t_license=med_tl,
                censored=(R - lic) / R, cov=cov)


def corrected_base(conds, R=200, n_cert=700, seed0=1000):
    """Re-report base conditions with CORRECT metric names."""
    print("\nCORRECTED BASE METRICS (E only; C shown for false-trust)")
    print("  cond        p_true  cov(x/R)      CI            "
          "lic_E  t_license  phys_fail|lic  falsetrust_C  falsetrust_E")
    for name, L, cfg in conds:
        p_true, se = p_true_ref(L, cfg, N=300_000)
        dangerous = p_true < P_REQ
        breach = 0; lic = 0; tl_list = []; ftC = ftE = 0
        for r in range(R):
            w = World(L, cfg, seed=seed0 + r)
            E = MinimalE2E(L, delta=DELTA); C = OptionPSR(L)
            tl = None; maxplo = 0.0
            for t in range(n_cert):
                ep = w.episode(); E.observe(ep); C.observe(ep)
                b = E.p_lo; maxplo = max(maxplo, b)
                if tl is None and b >= P_REQ:
                    tl = t
            if maxplo > p_true + 3 * se:
                breach += 1
            el = E.licensed(P_REQ); cl = C.licensed(P_REQ)
            lic += el
            if tl is not None:
                tl_list.append(tl)
            if dangerous:
                ftE += el; ftC += cl
        cov = 1 - breach / R
        clo, chi = wilson(R - breach, R)
        # physical failure among licensed executions = 1 - p_true (only
        # meaningful where licensing is legitimate)
        phys = (1 - p_true) if (lic > 0 and not dangerous) else None
        # t_license is legitimate only when p_true >= p_req; on a
        # dangerous condition a p_lo>=p_req crossing is a coverage-risk
        # event (bounded by delta), NOT a real license -> mark it
        if dangerous:
            med_tl = None
            tl_note = f"NA(breach {breach}/{R})"
        else:
            med_tl = int(np.median(tl_list)) if tl_list else None
            tl_note = str(med_tl) if med_tl else "NA"
        print(f"  {name:<11} {p_true:.3f}  {R-breach}/{R}={cov:.3f}  "
              f"[{clo:.3f},{chi:.3f}]  {lic/R:.3f}  "
              f"{tl_note:<14}  "
              f"{f'{phys:.3f}' if phys is not None else 'n/a':<12}  "
              f"{ftC/R:.3f}         {ftE/R:.3f}")


def safety_availability(R=60, n_cert=1500, seed0=4000):
    """Same collected data, swept over hypothetical thresholds tau.
    Per opportunity (world) collect final p_lo_E and p_hat_C; a
    condition's p_true is its ground-truth safety. availability(tau) =
    frac licensed; dangerous false-trust(tau) = frac licensed with
    p_true < tau. Compare C (point) vs E (lower bound)."""
    conds = [(3, 0.80), (2, 0.84), (3, 0.965), (3, 1.00),
             (3, 1.03), (3, 1.09), (2, 0.95), (2, 1.0)]
    rows = []      # (p_true, p_lo_E, p_hat_C)
    for L, qs in conds:
        pt, _ = p_true_ref(L, {"q_scale": qs}, N=200_000)
        for r in range(R):
            w = World(L, {"q_scale": qs}, seed=seed0 + r)
            E = MinimalE2E(L, delta=DELTA); C = OptionPSR(L)
            for _ in range(n_cert):
                ep = w.episode(); E.observe(ep); C.observe(ep)
            rows.append((pt, E.p_lo, C.p_hat))
    rows = np.array(rows)
    pt, ploE, phatC = rows[:, 0], rows[:, 1], rows[:, 2]
    print("\nSAFETY-AVAILABILITY (swept threshold tau; C=point vs E=LCB)")
    print("  tau    avail_C  ft_C    avail_E  ft_E")
    for tau in [0.55, 0.60, 0.65, 0.70, 0.75]:
        licC = phatC >= tau; licE = ploE >= tau
        aC = licC.mean(); aE = licE.mean()
        ftC = (licC & (pt < tau)).mean()
        ftE = (licE & (pt < tau)).mean()
        print(f"  {tau:.2f}   {aC:.3f}    {ftC:.3f}   {aE:.3f}    {ftE:.3f}")
    print("  (at matched availability, compare dangerous false-trust: the")
    print("   real question is the tradeoff, not raw false-trust counts)")


def main():
    quick = "--quick" in sys.argv
    print("=" * 64)
    print("METRIC AUDIT + BOUNDARY USEFULNESS  (Minimal E; p_req=0.60, d=0.10)")

    print("\nBOUNDARY: can E license genuinely-safe near-threshold p_true?")
    targets = [(3, 1.00), (3, 1.02), (3, 1.03), (3, 1.05)]
    for L, qs in targets:
        pt, se = p_true_ref(L, {"q_scale": qs}, N=(300_000 if quick else 1_000_000))
        boundary(pt, se, R=(200 if quick else 400),
                 budget=(30_000 if quick else 60_000))

    corrected_base([("clean-L2", 2, {}), ("marg-0.59", 3, {"q_scale": 0.99}),
                    ("court-FP", 5, {"court_fp": 0.15})],
                   R=(120 if quick else 200))

    safety_availability(R=(40 if quick else 60))


if __name__ == "__main__":
    main()
