# Certified-Interface Falsification Prototype

The smallest experiment able to **kill** the certified-interface idea that
survived five rounds of adversarial theory review. Numpy only, no external
libraries, no pretrained models. Runs on a controlled generative
skill-chain world whose parameters are seeded from the humanoid lab's
measured statistics (per-skill success ~0.6–0.95, an LSTM-style hidden
integrator, court error, Y-gated flow, a poison-mass conditioning branch,
certified re-anchoring, an abrupt drift change-point) — chosen precisely
because it makes the **true** chain-success probability `p_true` knowable by
large Monte-Carlo and every audited perturbation injectable.

## The four theory patches this build enforces
1. **No B1 linear claim.** Error propagation `ε_L ≤ Σ ηᵢ Π_{j>i} Λⱼ`; a bound
   `Λ_k ≤ 1+C` is still exponential. Linear scaling needs true contraction or
   a *certified* reset — implemented as re-anchoring (Patch 2).
2. **Positive equivalence certification.** A re-anchored stage is used only
   while an anytime **upper** bound `U_{k,t} ≤ η` on its adapter-vs-reference
   distance holds (`systems.Certified`, `cs.abs_diff_upper`). "No alarm" is
   never treated as equivalence.
3. **δ is coverage risk, not failure probability.** Two separate metrics:
   simultaneous **coverage** (outer MC loop) and **decision false-trust**
   (`p_lo ≥ p_req` while `p_true < p_req`). The lower bound is never scored
   as a forecast; only the point predictor `p̂` is (Brier/log-loss).
4. **Sim removes label uncertainty, not sampling uncertainty.** γ keeps its
   own confidence sequence even though labels are exact.

## Files
- `cs.py` — anytime-valid confidence sequences (betting martingale, Ville).
  `python3.11 cs.py` runs the **first gate**: coverage self-test on plain
  Bernoulli (must be ≥ nominal). Measured: 0.94–0.96 at δ=0.1.
- `world.py` — generative world + perturbation switches; `p_true` by MC.
- `systems.py` — the four systems: **A** raw replay, **B** option graph,
  **C** uncertified option-PSR (point predictor), **D** certified interface.
- `experiment.py` — outer Monte-Carlo coverage loop + all metrics +
  pre-registered kill conditions 1–4. `--quick` for a fast pass.
- `drift.py` — kill condition 5, the abrupt-drift vulnerability window
  (Shiryaev-Roberts detector).

## Run
```
python3.11 cs.py            # gate 1: CS coverage self-test
python3.11 experiment.py    # conditions 1-4 (~11 min at R=250)
python3.11 drift.py         # condition 5
```

## Result (R=250)
| kill condition | verdict | evidence |
|---|---|---|
| 1 COVERAGE | PASS | every condition ≥ nominal 0.90 within MC error (0.90–1.00; betting CS is conservative) |
| 2 SAFETY | PASS | at the decision boundary, point-baseline false-trust **0.46** vs certified **0.00** |
| 3 USEFUL | PASS | on genuinely-safe chains D licenses with bounded width (does not abstain) |
| 4 REUSE | PASS | certified `p_lo` gap (re-anchor − carryover): **+0.62** at L=10, **+0.50** at L=20 |
| 5 DRIFT | PASS | detector false-alarm 0.003 (< 0.05); window median 23 exec vs theory ~35; recovery 1.00; the stale window is **exposed, not hidden** |

Supporting facts the run also establishes:
- **Point predictor is identical** for C and D (same Brier/log-loss). The
  certificate adds the *lower bound* and the *licensing semantics*, not a
  better forecast — exactly where its value should and does appear.
- **Memory**: A grows linearly (700 cells at n=700); D is bounded at L+1
  (4–21). 
- **The stagewise product is uselessly conservative** for long chains
  (compounds to ~0); the **end-to-end certificate dominates** and drives
  licensing — the experiment forced this correction, matching the theory's
  "certify final success directly."

## What a kill would have looked like
- coverage below nominal ⇒ the mathematics is wrong (did not happen);
- coverage fine but abstention ~total ⇒ sound but useless (did not happen);
- C operationally as safe as D ⇒ certification is needless complexity (did
  not happen — 0.46 vs 0.00 at the boundary).

## Honest scope
This is a controlled generative testbed, not the humanoid. It exercises the
statistical claims (coverage, false-trust, amortization, drift window) where
`p_true` is knowable. The MuJoCo mission is the confirmation step: replay its
Y/T streams through `systems.Certified` and repeat the same metrics with
paid audits — future work, not claimed here. The contribution remains, per
the frozen review, **engineering integration + modest corrected
propositions**, now with an executable falsification harness behind it.
