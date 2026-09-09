# FROZEN: Minimal E — the surviving production research object

After D was empirically falsified as unnecessary complexity (D.p_lo == E.p_lo
bit-for-bit; identical re-certification cost), the certified system is:

**point predictor + end-to-end outcome stream + anytime-valid lower CS +
license/abstain rule + explicit invalidation/restart + drift detection with an
explicit vulnerability window.**

## Exact definition
- **System:** `systems.MinimalE2E` (class body 38 lines). Consumes only the
  per-episode mission-success bit `Tchain`.
- **Point predictor:** stagewise product x gamma (`p_hat`), for Brier/log-loss
  only — never scored on `p_lo`.
- **Certificate:** `cs.LowerCS(delta)` — betting martingale, Ville; grid 101
  means x lambda {0.25,0.5,1,2,4} capped 0.9/m; `p_lo = max rejected mean`.
- **License rule:** license iff `p_lo >= p_req`, else abstain. Valid at every
  stopping time (anytime).
- **Invalidation / restart:** on a digital dependency hash change, restart the
  CS (fresh `LowerCS`). Nothing subtler is kept.
- **Drift:** Shiryaev-Roberts detector on the mission-success stream,
  `R_t=(1+R_{t-1})*LR_t`, threshold `A=phase_len/beta`; on alarm, void + restart.
  The interval after an abrupt unobserved shift and before the alarm is the
  explicit VULNERABILITY WINDOW.

## Frozen constants
- delta = 0.10 ; p_req = 0.60 ; beta (drift) = 0.05
- audit: sim labels T exactly (still a sampling estimate for p_true, se attached)
- p_true reference: >= 300k (base) / 1M (boundary) MC, se reported; coverage
  events classified definite / ambiguous by 3*se(p_true)
- seeds: world seed0 + r ; reference stream seed0 + r + 500000

## What is deleted from D (diagnostics only, never license-bearing)
- stagewise per-skill CS as license inputs; the product `p_lo_chain`
- adapter equivalence certificates / gating (`abs_diff_upper`)
- gamma-as-composition; dependency-DAG beyond restart
Per-stage statistics are retained ONLY for localization / debugging.

## What falsified D (preserved, not hidden)
`certif/report.py` + `ablation.py` + task logs: D.p_lo == E.p_lo (0/200 worlds
differ; frac D beats E = 0.000); identical re-cert cost (16 vs 16, 46 vs 46);
D costs 4.4-5.4x runtime and 12-48 statistical objects vs E's 1, for zero
license-level benefit.

## Frozen commit
Ablation baseline 8769307; Minimal E frozen at this doc's commit.
No MuJoCo-specific retuning after results are observed.
