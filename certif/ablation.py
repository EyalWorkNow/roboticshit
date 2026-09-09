#!/usr/bin/env python3
"""DECISIVE ABLATION — C vs E vs D.

Question: does D's full certified-interface machinery add value beyond
baseline E (the same point predictor + a single anytime lower CS on
end-to-end mission success + the same license rule)?

Reports (Parts 3-9): prediction quality (Brier/log-loss on the POINT
predictor only), certification quality (coverage counts + Wilson CI,
width, cert cost, abstention, decision false-trust), and the two places
D could beat E: surgical re-certification after a localized controller
change, and scaling with chain length.

No p_lo is ever scored with Brier/log-loss. delta is coverage risk, not
a physical-failure budget.
"""
import sys
import numpy as np
from world import World
from systems import RawMemory, OptionGraph, OptionPSR, MinimalE2E, Certified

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


def core(name, L, cfg, family, R=200, n_cert=700, seed0=1000,
         reanchor_stages=None, n_ptrue=100_000, eval_batch=2000):
    """One condition: C, E, D on identical streams. Returns metrics."""
    p_true = World(L, {k: v for k, v in cfg.items() if k != "drift_at"},
                   seed=7).p_true(n_ptrue)
    dangerous = p_true < P_REQ
    # per-system accumulators
    br = {"E": 0, "D": 0}                       # coverage breaches
    w = {"E": [], "D": []}
    ft = {"C": 0, "E": 0, "D": 0, "A": 0}
    lic = {"C": 0, "E": 0, "D": 0}
    tcert = {"E": [], "D": []}
    brier = {"C": [], "D": [], "E": []}
    memE = []

    for r in range(R):
        wd = World(L, cfg, seed=seed0 + r)
        wref = World(L, cfg, seed=seed0 + r + 500_000)
        C = OptionPSR(L); E = MinimalE2E(L, delta=DELTA)
        D = Certified(L, delta=DELTA, reanchor_stages=reanchor_stages)
        A = RawMemory(L)
        ever = {"E": False, "D": False}
        tl = {"E": None, "D": None}
        for t in range(n_cert):
            ep = wd.episode(); refep = wref.episode()
            C.observe(ep); A.observe(ep)
            E.observe(ep); D.observe(ep, ref_ep=refep)
            for nm, ob in [("E", E), ("D", D)]:
                if ob.p_lo > p_true + 1e-9:
                    ever[nm] = True
                if tl[nm] is None and ob.p_lo >= P_REQ:
                    tl[nm] = t
        for nm in ("E", "D"):
            br[nm] += ever[nm]
            w[nm].append(p_true - (E if nm == "E" else D).p_lo)
            if tl[nm] is not None:
                tcert[nm].append(tl[nm])
        cl, el, dl, al = (C.licensed(P_REQ), E.licensed(P_REQ),
                          D.licensed(P_REQ), A.licensed(P_REQ))
        lic["C"] += cl; lic["E"] += el; lic["D"] += dl
        if dangerous:
            ft["C"] += cl; ft["E"] += el; ft["D"] += dl; ft["A"] += al
        Tb = np.array([wd.episode()["Tchain"] for _ in range(eval_batch)])
        for nm, ob in [("C", C), ("D", D), ("E", E)]:
            ph = np.clip(ob.p_hat, 1e-6, 1 - 1e-6)
            brier[nm].append(float(np.mean((ph - Tb) ** 2)))
        memE.append(E.memory_cells())

    covE = 1 - br["E"] / R; covD = 1 - br["D"] / R
    ceE, ceD = wilson(R - br["E"], R), wilson(R - br["D"], R)
    print(f"\n== {name} [{family}] L={L} p_true={p_true:.3f} "
          f"{'DANGEROUS' if dangerous else 'safe'} ==")
    print(f"  coverage  E {covE:.3f} [{ceE[0]:.3f},{ceE[1]:.3f}] ({R-br['E']}/{R})"
          f"   D {covD:.3f} [{ceD[0]:.3f},{ceD[1]:.3f}] ({R-br['D']}/{R})")
    print(f"  width     E {np.mean(w['E']):.3f}  D {np.mean(w['D']):.3f}"
          f"   | p_lo==? {'IDENTICAL' if abs(np.mean(w['E'])-np.mean(w['D']))<0.005 else 'DIFFER'}")
    print(f"  false-trust C {ft['C']/R:.3f}  E {ft['E']/R:.3f}  "
          f"D {ft['D']/R:.3f}  A {ft['A']/R:.3f}   (dangerous={dangerous})")
    print(f"  license   C {lic['C']/R:.3f}  E {lic['E']/R:.3f}  D {lic['D']/R:.3f}"
          f"   | t_cert E {int(np.median(tcert['E'])) if tcert['E'] else '-'}"
          f" D {int(np.median(tcert['D'])) if tcert['D'] else '-'}")
    print(f"  Brier(point) C {np.mean(brier['C']):.3f}  E {np.mean(brier['E']):.3f}"
          f"  D {np.mean(brier['D']):.3f}   | mem E {np.mean(memE):.0f}")
    return dict(name=name, family=family, L=L, p_true=p_true,
                dangerous=dangerous, covE=covE, covD=covD,
                cov_ok_E=(covE + 2 * np.sqrt(covE * (1 - covE) / R)) >= 1 - DELTA,
                cov_ok_D=(covD + 2 * np.sqrt(covD * (1 - covD) / R)) >= 1 - DELTA,
                wE=float(np.mean(w["E"])), wD=float(np.mean(w["D"])),
                ftC=ft["C"] / R, ftE=ft["E"] / R, ftD=ft["D"] / R,
                licE=lic["E"] / R, licD=lic["D"] / R,
                tcE=(np.median(tcert["E"]) if tcert["E"] else None),
                tcD=(np.median(tcert["D"]) if tcert["D"] else None),
                abstainE=1 - lic["E"] / R, abstainD=1 - lic["D"] / R)


def recert(R=150, n_pre=500, n_post=800, seed0=6000):
    """Surgical re-certification after a localized controller change.
    A controller update to ONE skill (stage 2) changes its success and
    invalidates every certificate depending on it. Compare the sample
    cost to RESTORE a valid license:
      E: must restart the whole end-to-end CS from scratch.
      D-surgical: keeps the OTHER stages' certificates (their controllers
        did not change) and re-certifies only stage 2, licensing via the
        stagewise product (a valid lower bound, more conservative).
    Both must maintain coverage. This is the decisive place D could win."""
    print("\n" + "#" * 60 + "\nRE-CERTIFICATION after a localized controller change")
    out = {}
    for L, qs in [(3, 1.2), (6, 1.9)]:
        # pre-change chain comfortably above p_req so BOTH systems can
        # re-license after a localized controller change to stage 2
        pre = {"q_scale": qs}
        # post: same but a distinct seed regime; stage-2 change modelled
        # as a fresh controller (its Y-history is reset for both systems)
        p_true = World(L, pre, seed=7).p_true(80_000)
        eE, eD = [], []            # episodes to restore license
        covE = covD = 0
        clearedE = clearedD = 0
        for r in range(R):
            wd = World(L, pre, seed=seed0 + r)
            wref = World(L, pre, seed=seed0 + r + 900_000)
            E = MinimalE2E(L, delta=DELTA)
            D = Certified(L, delta=DELTA, reanchor_stages=None)
            # establish both certificates
            for _ in range(n_pre):
                ep = wd.episode(); E.observe(ep); D.observe(ep, ref_ep=wref.episode())
            # localized controller change to stage 2 -> invalidate:
            #   E restarts end-to-end; D restarts ONLY stage 2 + gamma
            E.e2e = MinimalE2E(L, delta=DELTA).e2e          # full restart
            from cs import LowerCS
            D.e2e = LowerCS(DELTA)                          # e2e also depends
            D.qcs[2] = LowerCS(DELTA / (L + 1))             # surgical: stage 2 only
            D.gcs = LowerCS(DELTA / (L + 1))                # gamma depends on all
            tE = tD = None
            for t in range(n_post):
                ep = wd.episode(); refep = wref.episode()
                E.observe(ep); D.observe(ep, ref_ep=refep)
                if tE is None and E.p_lo >= P_REQ:
                    tE = t
                # D licenses via EITHER end-to-end OR the stagewise product
                if tD is None and max(D.p_lo, D.p_lo_chain) >= P_REQ:
                    tD = t
            # coverage over the post stream: a valid lower bound must
            # never exceed p_true at the end of the stream
            covE += (E.p_lo <= p_true + 1e-9)
            covD += (max(D.p_lo, D.p_lo_chain) <= p_true + 1e-9)
            if tE is not None:
                eE.append(tE); clearedE += 1
            if tD is not None:
                eD.append(tD); clearedD += 1
        mE = int(np.median(eE)) if eE else None
        mD = int(np.median(eD)) if eD else None
        print(f"  L={L} p_true={p_true:.3f}: re-cert episodes  "
              f"E(end-to-end restart) median {mE} (cleared {clearedE}/{R})  |  "
              f"D(surgical product) median {mD} (cleared {clearedD}/{R})")
        print(f"        coverage post-change  E {covE/R:.3f}  D {covD/R:.3f}  "
              f"(target >= {1-DELTA})")
        out[L] = (mE, mD)
    return out


def scaling(res):
    """Part 7: width / abstention / cert-cost vs L (clean chains)."""
    print("\n" + "#" * 60 + "\nSCALING vs chain length (baseline E = the certificate)")
    rows = [r for r in res if r["family"] == "scale"]
    rows.sort(key=lambda r: r["L"])
    print("  L   p_true   E.width   E.tcert   E.abstain")
    for r in rows:
        tc = int(r["tcE"]) if r["tcE"] is not None else None
        print(f"  {r['L']:<3} {r['p_true']:.3f}    {r['wE']:.3f}    "
              f"{str(tc):<6}   {r['abstainE']:.3f}")
    print("  (width/abstention rise with L because deeper clean chains have"
          " lower p_true; the certificate stays VALID — no error explosion)")


def main():
    quick = "--quick" in sys.argv
    R = 100 if quick else 200
    res = []
    # scaling (clean chains) — establishes D==E and no error explosion
    for L in ([2, 5, 10] if quick else [2, 5, 10, 20]):
        res.append(core(f"clean-L{L}", L, {}, "scale", R=R))
    # safety margin (separates C from E,D)
    res.append(core("marg-0.59", 3, {"q_scale": 0.99}, "marginal",
                    R=R, n_cert=400))
    res.append(core("marg-0.56", 3, {"q_scale": 0.965}, "marginal",
                    R=R, n_cert=400))
    # perturbations (coverage stress + D-vs-E)
    for nm, L, cfg in [("hidden", 8, {"hidden_state": True}),
                       ("reloc", 5, {"reloc": True}),
                       ("friction", 5, {"friction": True}),
                       ("sensor-bias", 5, {"sensor_bias": True}),
                       ("court-FP", 5, {"court_fp": 0.15}),
                       ("poison", 6, {"poison": 0.15})]:
        res.append(core(nm, L, cfg, "perturb", R=R))

    # ---- verdict on C vs E vs D ----
    print("\n" + "=" * 60 + "\nABLATION VERDICT (C vs E vs D)")
    cov_ok = all(r["cov_ok_E"] and r["cov_ok_D"] for r in res)
    marg = [r for r in res if r["family"] == "marginal"]
    pt_ft = lambda r: r["ftC"]
    safety_C = sum(pt_ft(r) for r in marg)
    safety_E = sum(r["ftE"] for r in marg)
    safety_D = sum(r["ftD"] for r in marg)
    # is D materially different from E anywhere?
    de_gap = max(abs(r["wE"] - r["wD"]) for r in res)
    de_ft = max(abs(r["ftE"] - r["ftD"]) for r in res)
    de_lic = max(abs(r["licE"] - r["licD"]) for r in res)
    print(f"  COVERAGE (E & D)          : {'PASS' if cov_ok else 'FAIL'}")
    print(f"  SAFETY at margin  C={safety_C:.2f}  E={safety_E:.2f}  D={safety_D:.2f}")
    print(f"  D vs E  max|width gap|={de_gap:.3f}  max|ft gap|={de_ft:.3f}  "
          f"max|license gap|={de_lic:.3f}")
    identical = de_gap < 0.01 and de_ft < 0.02 and de_lic < 0.05
    label = ("STATISTICALLY IDENTICAL on base conditions" if identical
             else "DIFFERENT on base conditions")
    print(f"  => D and E are {label}")

    scaling(res)
    rc = recert(R=(80 if quick else 150))
    # does D re-certify materially cheaper than E anywhere?
    d_beats_e_recert = any(
        mD is not None and mE is not None and mD < 0.7 * mE
        for (mE, mD) in rc.values())

    print("\n" + "=" * 60)
    print("INTERPRETATION")
    if not cov_ok:
        decision = "KILL"
        print("  CASE 4: coverage lost -> STOP, implementation/math error.")
    elif identical and not d_beats_e_recert:
        decision = "SIMPLIFY"
        print("  CASE 1: E captures ALL measured value. D == E on coverage,")
        print("  safety, usefulness AND re-certification cost. D's stagewise/")
        print("  interface/lifecycle machinery adds only diagnostics")
        print("  (localization), not license-level value.")
    elif d_beats_e_recert or not identical:
        decision = "GO"
        print("  CASE 2: D materially outperforms E somewhere -> full")
        print("  architecture earns incremental value.")
    else:
        decision = "SIMPLIFY"
    print(f"\n  DECISION: {decision}")
    print("  (MuJoCo confirmation of the FULL system is warranted only on GO;")
    print("   on SIMPLIFY, the sensible next step is confirming E on real")
    print("   dynamics — a smaller claim than originally scoped.)")


if __name__ == "__main__":
    main()
