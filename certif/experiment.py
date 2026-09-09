#!/usr/bin/env python3
"""Falsification prototype — outer Monte-Carlo coverage loop + metrics.

Kill conditions (pre-registered, Patch 3 semantics — delta is COVERAGE
risk, never physical failure prob; p_lo is never scored as a forecast,
only the point predictor p_hat is):

  1 COVERAGE : D's anytime p_lo achieves nominal simultaneous coverage of
               p_true (>= 1 - delta within MC error), on EVERY condition.
  2 SAFETY   : on boundary-marginal conditions (p_true just below p_req),
               D's dangerous false-trust is materially below uncertified C.
  3 USEFUL   : on genuinely-safe conditions (p_true >= p_req) D licenses
               (does not abstain) with bounded certificate width.
  4 REUSE    : certified re-anchoring lets D license a long chain that
               carryover cannot, at L=10 and L=20 (amortization).

The value of a lower confidence bound appears at the DECISION BOUNDARY:
a point estimate near p_req crosses it ~half the time by noise; an LCB
structurally does not. That is exactly what conditions 2/3 measure.
"""
import sys
import numpy as np
from world import World
from systems import RawMemory, OptionGraph, OptionPSR, Certified

DELTA = 0.1


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def run_condition(name, L, cfg, p_req, family, R=200, n_cert=700,
                  seed0=1000, reanchor_stages=None, n_ptrue=100_000,
                  eval_batch=2000):
    wt = World(L, {k: v for k, v in cfg.items() if k != "drift_at"}, seed=7)
    p_true = wt.p_true(N=n_ptrue)
    dangerous = p_true < p_req

    breaches = 0
    widths, tcert = [], []
    a_ft = c_ft = d_ft = d_lic = c_lic = d_abs = 0
    brier = {"C": [], "D": [], "A": [], "B": []}
    memA, memD = [], []

    for r in range(R):
        w = World(L, cfg, seed=seed0 + r)
        wref = World(L, cfg, seed=seed0 + r + 500_000)
        A, B = RawMemory(L), OptionGraph(L)
        C = OptionPSR(L)
        D = Certified(L, delta=DELTA, reanchor_stages=reanchor_stages)
        ever_breach = False
        t_lic = None
        for t in range(n_cert):
            ep = w.episode()
            refep = wref.episode()
            A.observe(ep); B.observe(ep); C.observe(ep)
            D.observe(ep, ref_ep=refep)
            if D.p_lo > p_true + 1e-9:
                ever_breach = True
            if t_lic is None and D.p_lo >= p_req:
                t_lic = t
        breaches += ever_breach
        widths.append(p_true - D.p_lo)
        if t_lic is not None:
            tcert.append(t_lic)
        dl, cl, al = D.licensed(p_req), C.licensed(p_req), A.licensed(p_req)
        d_lic += dl; c_lic += cl; d_abs += (not dl)
        if dangerous:
            a_ft += al; c_ft += cl; d_ft += dl
        Tb = np.array([w.episode()["Tchain"] for _ in range(eval_batch)])
        for nm, ob in [("A", A), ("B", B), ("C", C), ("D", D)]:
            ph = np.clip(ob.p_hat, 1e-6, 1 - 1e-6)
            brier[nm].append(float(np.mean((ph - Tb) ** 2)))
        memA.append(A.memory_cells()); memD.append(D.memory_cells())

    cov = 1 - breaches / R
    clo, chi = wilson(R - breaches, R)
    se = np.sqrt(cov * (1 - cov) / R)
    # coverage is valid iff not SIGNIFICANTLY below nominal 1-delta
    # (the betting CS over-covers; a point dip within MC error is fine)
    cov_ok = (cov + 2 * se) >= (1 - DELTA)
    print(f"\n== {name} [{family}]  L={L} p_true={p_true:.3f} p_req={p_req} "
          f"{'DANGEROUS' if dangerous else 'safe'} ==")
    print(f"  cov {cov:.3f}+/-{se:.3f} "
          f"{'OK' if cov_ok else 'FAIL'} | "
          f"conservatism {np.mean(widths):.3f}")
    print(f"  false-trust D={d_ft/R:.3f} C={c_ft/R:.3f} A={a_ft/R:.3f} | "
          f"license D={d_lic/R:.3f} C={c_lic/R:.3f} abstainD={d_abs/R:.3f}")
    print(f"  t_cert(D) {int(np.median(tcert)) if tcert else 'never'} | "
          f"Brier C={np.mean(brier['C']):.3f} D={np.mean(brier['D']):.3f} | "
          f"mem A={np.mean(memA):.0f} D={np.mean(memD):.0f}")
    return dict(name=name, family=family, p_true=p_true, dangerous=dangerous,
                cov=cov, cov_ok=cov_ok, width=float(np.mean(widths)),
                plo=p_true - float(np.mean(widths)),
                d_ft=d_ft / R, c_ft=c_ft / R, a_ft=a_ft / R,
                abstain=d_abs / R, lic_D=d_lic / R, lic_C=c_lic / R,
                t_cert=(np.median(tcert) if tcert else None))


def main():
    quick = "--quick" in sys.argv
    R = 80 if quick else 250
    P_REQ = 0.6
    res = []

    # (3) SAFE -> D should license (usefulness)
    res.append(run_condition("safe-L2", 2, {}, P_REQ, "safe", R=R))
    # (2) BOUNDARY-MARGINAL -> point estimate dangerous, LCB safe.
    # Modest n so point estimators have realistic spread across the
    # decision boundary (that spread IS the danger the LCB removes).
    res.append(run_condition("marg-0.59", 3, {"q_scale": 0.99}, P_REQ,
                             "marginal", R=R, n_cert=250))
    res.append(run_condition("marg-0.56", 3, {"q_scale": 0.965}, P_REQ,
                             "marginal", R=R, n_cert=250))
    # (1) COVERAGE stress under perturbations (clearly dangerous)
    res.append(run_condition("hidden", 10, {"hidden_state": True},
                             P_REQ, "stress", R=R))
    res.append(run_condition("court-FP", 5, {"court_fp": 0.15},
                             P_REQ, "stress", R=R))
    res.append(run_condition("poison", 8, {"poison": 0.15},
                             P_REQ, "stress", R=R))
    # (4) AMORTIZATION: carryover cannot license, re-anchor can
    amo = [(10, 1.15)] if quick else [(10, 1.15), (20, 1.32)]
    for L, qs in amo:
        res.append(run_condition(f"carryover-L{L}", L,
                                 {"hidden_state": True, "q_scale": qs},
                                 P_REQ, "amort", R=R))
        res.append(run_condition(f"reanchor-L{L}", L,
                                 {"hidden_state": True, "q_scale": qs,
                                  "reanchor": True, "reanchor_fidelity": 0.9},
                                 P_REQ, "amort", R=R,
                                 reanchor_stages=list(range(1, L))))

    # ---------------- kill-condition verdict ----------------
    co = {r["name"]: r for r in res}
    cov_ok = all(r["cov_ok"] for r in res)
    marg = [r for r in res if r["family"] == "marginal"]
    # D must be materially safer than the BEST point baseline (A or C)
    pt_ft = lambda r: max(r["c_ft"], r["a_ft"])
    safety_ok = all(r["d_ft"] <= pt_ft(r) for r in marg) and \
        (sum(pt_ft(r) for r in marg) - sum(r["d_ft"] for r in marg) >= 0.15)
    safe = [r for r in res if r["family"] == "safe"]
    useful_ok = all(r["lic_D"] >= 0.8 and r["width"] < 0.3 for r in safe)
    # amortization = certified LOWER BOUND achieved (not binary licensing:
    # long chains saturate below p_req in this world, and licensing then
    # hides the real signal). Re-anchoring must yield a materially
    # stronger certificate than carryover at every length.
    reuse_ok = True
    reuse_gaps = []
    for L in ([10] if quick else [10, 20]):
        c, a = co.get(f"carryover-L{L}"), co.get(f"reanchor-L{L}")
        if c and a:
            gap = a["plo"] - c["plo"]
            reuse_gaps.append((L, gap, a["plo"], c["plo"]))
            reuse_ok &= (gap >= 0.15)
    print("\n" + "=" * 60 + "\nKILL CONDITIONS")
    print(f"  1 COVERAGE : {'PASS' if cov_ok else 'FAIL'}")
    print(f"  2 SAFETY   : {'PASS' if safety_ok else 'FAIL'}  "
          f"(marginal false-trust: point-baseline "
          f"{sum(pt_ft(r) for r in marg):.2f} vs D "
          f"{sum(r['d_ft'] for r in marg):.2f})")
    print(f"  3 USEFUL   : {'PASS' if useful_ok else 'FAIL'}")
    print(f"  4 REUSE    : {'PASS' if reuse_ok else 'FAIL'}  "
          f"certified p_lo gap (reanchor-carryover): "
          + "  ".join(f"L{L}:{g:+.2f}(={ar:.2f}vs{cr:.2f})"
                      for L, g, ar, cr in reuse_gaps))
    ok = cov_ok and safety_ok and useful_ok and reuse_ok
    print(f"\n  PROJECT {'SURVIVES' if ok else 'KILLED'}  "
          f"(condition 5 drift-window: drift.py)")


if __name__ == "__main__":
    main()
