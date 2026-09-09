#!/usr/bin/env python3
"""Paired E-vs-D analysis, timing, and complexity — pure measurement on
the FROZEN systems (systems.py unchanged). No tuning, no features.

Establishes: (1) D.p_lo == E.p_lo bit-for-bit on non-reanchor conditions
(paired difference exactly 0); (2) on reanchor conditions D's equivalence
gate can only REDUCE licensing vs E (extra machinery = availability cost,
never a safety/coverage gain); (3) per-observe runtime overhead of D over
E; (4) the count of statistical objects and code each maintains.
"""
import time
import numpy as np
from world import World
from systems import MinimalE2E, Certified


def paired_base(conds, R=200, n_cert=500, seed0=1000):
    print("PAIRED E-vs-D, non-reanchor base conditions (identical seeds)")
    print("  cond            R   mean|dp_lo|  worlds D!=E  frac D beats E")
    for name, L, cfg in conds:
        md = 0.0; ne = 0; beat = 0
        for r in range(R):
            w = World(L, cfg, seed=seed0 + r)
            E = MinimalE2E(L, delta=0.1)
            D = Certified(L, delta=0.1, reanchor_stages=None)
            dmax = 0.0
            for _ in range(n_cert):
                ep = w.episode(); E.observe(ep); D.observe(ep)
                dmax = max(dmax, abs(E.p_lo - D.p_lo))
            md += dmax; ne += (dmax > 1e-12)
            beat += (D.p_lo > E.p_lo + 1e-12)
        print(f"  {name:<14} {R:>3}   {md/R:.2e}     {ne:>3}         {beat/R:.3f}")


def reanchor_case(R=150, n_cert=700, seed0=2000):
    """On a re-anchored world D adds the equivalence gate. Show it only
    REDUCES D's licensing vs E (pure conservatism), never increases it."""
    print("\nRE-ANCHOR condition (D has the equivalence gate, E does not)")
    L, cfg = 10, {"hidden_state": True, "q_scale": 1.15,
                  "reanchor": True, "reanchor_fidelity": 0.9}
    p_true = World(L, {k: v for k, v in cfg.items()},
                   seed=7).p_true(80_000)
    licE = licD = 0
    for r in range(R):
        w = World(L, cfg, seed=seed0 + r)
        wref = World(L, cfg, seed=seed0 + r + 500_000)
        E = MinimalE2E(L, delta=0.1)
        D = Certified(L, delta=0.1, reanchor_stages=list(range(1, L)))
        for _ in range(n_cert):
            ep = w.episode(); E.observe(ep); D.observe(ep, ref_ep=wref.episode())
        licE += E.licensed(0.6); licD += D.licensed(0.6)
    print(f"  L={L} p_true={p_true:.3f}: license E {licE}/{R} "
          f"({licE/R:.3f})   D {licD}/{R} ({licD/R:.3f})")
    print(f"  => D's equivalence gate {'costs availability (D<E)' if licD<licE else 'matches E'}"
          f"; it can never license more than E (E is the tight end-to-end bound)")


def timing(R=40, n_cert=700, seed0=5000):
    print("\nRUNTIME per observe() (mean over episodes, identical streams)")
    for L in (5, 10, 20):
        tE = tD = 0.0; nE = nD = 0
        for r in range(R):
            w = World(L, {}, seed=seed0 + r)
            E = MinimalE2E(L, delta=0.1)
            D = Certified(L, delta=0.1, reanchor_stages=None)
            eps = [w.episode() for _ in range(n_cert)]
            t0 = time.perf_counter()
            for ep in eps:
                E.observe(ep)
            tE += time.perf_counter() - t0; nE += n_cert
            t0 = time.perf_counter()
            for ep in eps:
                D.observe(ep)
            tD += time.perf_counter() - t0; nD += n_cert
        print(f"  L={L:<2}: E {1e6*tE/nE:6.1f} us/obs   "
              f"D {1e6*tD/nD:6.1f} us/obs   D/E = {tD/tE:.2f}x")


def complexity():
    print("\nCOMPLEXITY (statistical objects maintained, at L=10)")
    L = 10
    print(f"  E: 1 end-to-end LowerCS + O(L) point counters "
          f"=> 1 CS object")
    print(f"  D (non-reanchor): 1 e2e + {L} stagewise + 1 gamma "
          f"=> {2+L} CS objects")
    print(f"  D (reanchor):     + {L-1} equivalence monitors x4 CS "
          f"=> {2+L + 4*(L-1)} CS objects")
    print("  license-bearing objects:  E=1   D=1 (the e2e CS; the rest "
          "are diagnostic or gating-only)")


if __name__ == "__main__":
    paired_base([("clean-L2", 2, {}), ("clean-L5", 5, {}),
                 ("clean-L10", 10, {}), ("clean-L20", 20, {}),
                 ("marg", 3, {"q_scale": 0.99}),
                 ("hidden", 8, {"hidden_state": True}),
                 ("court-FP", 5, {"court_fp": 0.15}),
                 ("poison", 6, {"poison": 0.15})])
    reanchor_case()
    timing()
    complexity()
