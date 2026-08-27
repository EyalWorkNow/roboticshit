# The USK Gauntlet — rules (v1)

A public benchmark for sensorimotor claims, built on one premise: **a
single-seed result is an anecdote**. This repo's own history is the
motivation — the same harvester code, bit-deterministic, flips from 2/7 to
0/7 fruit binned when one extra random draw shifts the noise streams. Any
leaderboard that accepts single runs rewards exactly that flip.

## What a submission is

A submission for any Gauntlet task is a **panel artifact**, not a score:

1. **Explicit seed vector.** The system under test must accept a seed input
   such that every run is bit-replayable (`seed -> identical log`). Hidden
   RNG disqualifies: determinism per seed is what makes a panel N
   experiments instead of N anecdotes.
2. **N-member panel.** N ≥ 30 members at declared seeds 0..N-1 (no seed
   shopping: the seed set is consecutive from zero, declared before running).
3. **Per-member metrics + outcome predicate** in machine-readable form
   (this repo emits `exam/panel_results.json`; any equivalent is fine).
4. **The bound, not the mean.** The reported number for a claim is the
   Clopper-Pearson lower confidence bound at declared delta (default 0.05):

       p_reported = BetaInv(delta; s, N - s + 1)     (s successes of N)

   The point estimate may be shown alongside, never alone.
5. **Perturbation scope declared.** What varied across members (noise
   streams, layouts, physics jitter) and what stayed fixed — the certificate
   is only as wide as the declared scope.
6. **Replay instructions.** One command that reproduces member k bit-exactly.

## Verification

A submission is verifiable if a third party can (a) re-run any member from
its seed and reproduce its log, and (b) recompute the bound from the raw
outcomes. Reference tooling in this repo: `tools/panel_runner.py` (panel +
bounds), `tools/validate_dossier.py` (independent hash verification of the
claim ledger, no USK imports).

## Tasks (initial set, from this repo's exam)

| task | outcome predicate | reference bound source |
|---|---|---|
| harvest-field | ≥1 fruit engine-verified in the bin | `exam/PANEL_REPORT.md` |
| harvest-perception | ≥5 verified tactile grasps | same |
| lying-camera | injected +30 mm bias caught within 15 mm | same |
| lying-camera-recovery | caught AND (direct grasp or fruit binned) | same |

Single-seed smoke gates remain in the exam battery — they are development
tripwires, not benchmark results. The leaderboard column is the bound.

## Why this shape

- **Seeds consecutive from zero** kills seed shopping.
- **The lower bound** kills small-N bravado: 3/3 reports 0.37, not 1.00.
- **Bit-replay** makes every claimed member auditable after the fact.
- **Declared scope** keeps certificates honest about what they cover —
  the same discipline this repo applies to its braking certificates
  (coverage stated, never extrapolated).
