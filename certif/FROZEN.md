# FROZEN CONFIGURATION — ablation baseline (do not tune after seeing results)

Frozen at commit **22930ac** (parent of the ablation commit). Any change
below after seeing ablation results is POST-HOC and triggers a fresh
evaluation.

## Statistical
- delta (CS coverage risk) = 0.10
- p_req (deployment requirement) = 0.60
- betting-CS: mean grid 101 pts on [0,1]; lambda mix {0.25,0.5,1,2,4},
  capped at 0.9/m; threshold 1/delta; lower bound = max rejected mean
- audit rate: sim = 1.0 (all episodes labelled T); hardware path would
  subsample (not exercised here)
- gamma: own LowerCS at delta/(L+1) (diagnostic only; not license-bearing)

## Decision rule (identical for C, D, E)
- license execution iff p_lo >= p_req  (C uses p_hat; D,E use p_lo)
- point predictor p_hat = prod_k q_hat_k^Y * gamma_hat  (identical C/D/E)

## Re-anchoring (D only)
- eta (equivalence tolerance) = 0.15
- equivalence monitor: abs_diff_upper at delta=0.10
- reanchor stages = 1..L-1 when enabled

## Drift detector (Shiryaev-Roberts)
- BETA = 0.05 ; threshold A = phase_len / BETA
- p0 = p_hi - 0.03 ; p1 = p_req - 0.08

## Experiment loop
- outer replications R = 250 (marginals 250); n_cert = 700 (marginals 400)
- n_ptrue (ground-truth MC) = 100_000 ; eval_batch = 2000
- seeds: world seed0=1000+r ; reference stream seed0+r+500000
- coverage criterion: cov + 2*SE >= 1-delta (not significantly below nominal)

## World (generative testbed; params seeded from measured humanoid stats)
- Q_BASE[20] in [0.86,0.97]; H_KICK[20] in [0,0.25]
- alignment: entry N(0,0.1); carryover step N(0,0.15); basin sigma 0.6
- hidden integrator collapse threshold |h|>0.6
- poison branch success 0.15; court base FN b=0.03; sensor_bias +0.10
- reanchor_fidelity default 0.9

## Systems
- A raw replay (linear memory) ; B option graph ; C uncertified option-PSR
  (point predictor) ; D full certified ; E minimal end-to-end certificate
- memory: A linear in n; B,C,E,D bounded at O(L)
