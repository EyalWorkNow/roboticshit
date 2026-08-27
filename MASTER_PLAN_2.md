# USK → The Compounding Machine: master plan II

Successor to `MASTER_PLAN.md` (all of whose phases are executed and gated:
Bet 1 SD1–SD3, Bet 2, ledger calculus, certificates, skill algebra,
self-curriculum, and the lying-camera closure). The standing rule survives:
every radical claim below arrives with the test that would kill it.

---

## Stage 0 — Forensic Dissection of the Current Model

**What exists and is verified.** A body-agnostic engine that derives its own
kinematic structure from one wrist IMU + encoders (0.01°, mm-class), generates
its own spatial regressor (12n parameters, 1.4e-14 vs hand-derived), earns
runtime safety certificates from its own braking experiments, records all
knowledge as falsifiable claims on an append-only hashed ledger, composes and
transfers taught skills across embodiments (2-D → 3-D torque arm), tunes
itself by evidence-gated self-experiment (out-tuning the engineer 6.5 vs 4.5),
audits its own camera against touch and catches a lying detector via tactile
search. 21 C++ suites + 9 MuJoCo layers, all hard gates, bit-exact replay.

**The five value ceilings, quantified:**

- **C1 — Point certification.** Every gate certifies ONE seed. The harvester
  taught the lesson brutally: a single extra RNG draw flips the same code
  from 2/7 to 0/7, deterministically. Information-theoretically a single-seed
  gate carries ≈1 bit about the outcome *distribution*; the system's true
  success probability p is unmeasured, and its robustness margin is exactly
  zero measured bits. Everything downstream (papers, certificates, skill
  adoption decisions) inherits this: the self-curriculum adopted amendments
  on one-seed score differences that Stage-0 honesty must admit could be
  noise realizations.
- **C2 — Knowledge dies with the process.** The epistemic ledger is
  append-only and hashed — and lives in RAM. Nothing earned in one session,
  one mission, or one body survives to the next except through the engineer
  editing code. The UR5e's hard-won servo-flex bootstrap does not *transfer*
  to the Panda as knowledge; it transfers as my code. A machine whose
  knowledge cannot compound has a hard value ceiling: it is a demonstration,
  not an asset that appreciates.
- **C3 — Closed competence space.** The self-curriculum searches a declared
  knob grid (~18 combinations). It cannot mint a *program*: the skill algebra
  (seq/retarget/transfer3d) exists but only the engineer composes it. The
  machine tunes; it does not invent.
- **C4 — Certificates without coverage.** The braking bound 0.74v+0.55 is
  affine-empirical over the probed excitation manifold, with no stated
  measure of that manifold. Outside it, the model-distrust fallback is the
  only guard. A certificate that cannot state its own coverage is a promise
  with an unstated asterisk.
- **C5 — No consumable surface.** Value today = codebase + three paper
  drafts. A robot vendor, insurer, or integrator cannot *consume* any of it
  without adopting the whole stack. Nothing is productized.

**Valuation autopsy (labeled estimate, not fact):** as a research artifact
with papers, the open-market value is research-acquisition tier. What blocks
the jump of 1–2 orders of magnitude is precisely C1–C5: claims about points,
knowledge that evaporates, competence that cannot grow, certificates without
coverage, and no product surface.

---

## Stage 1 — Foundational Theoretical Rupture

Three new formal objects replace the old foundations.

**R1 — The Margin Calculus: a claim's scope is a MEASURE, not a predicate.**
Replace the pass/fail gate G(seed) with a *margin functional*. For a policy π
and a perturbation space Θ (noise-stream seeds, sensor σ inflation, physical
parameter jitter) with base point θ₀:

    μ(π, r) = P_{θ ~ U(B_r(θ₀))} [ Φ(π, θ) = 1 ]

The published object is the *margin profile* r ↦ p̂(r) with a distribution-free
concentration bound (binomial tail / Hoeffding):

    P(success at radius r) ≥ p̂(r) − sqrt( ln(1/δ) / (2N) )

Gates migrate from booleans to (p, δ, N, r) *certificates of distribution*.
Determinism is not abandoned — it is what makes every panel member replayable;
we certify distributions while retaining bit-exact reproduction of every
sample. Violated convention: the field's habit of single-seed benchmark
claims. Justification: the harvester's own measured 2/7↔0/7 flip is the
counterexample that kills point certification as a concept.

**R2 — The Corpus: knowledge as a compounding, transferable asset.**
The epistemic ledger becomes persistent and *typed by scope*:

    claim = ⟨proposition, evidence, falsifier, scope-measure, transfer-class⟩
    transfer-class ∈ { instance, body-class, body-invariant }

with a transfer morphism T_{B→B'} that carries a claim to a new body as a
*probationary prior*: variance inflated, status returned to probation, its
falsifier re-armed on the new body. Axiom: **a transferred claim is a
hypothesis again** — compounding without dogma. The Corpus is serialized,
hash-chained across sessions, and is itself the appreciating asset: every
mission run anywhere deposits into it.

**R3 — Program minting: the curriculum searches the skill algebra.**
Extend the amendment DSL from knob values to *terms of the skill grammar*:

    S ::= prim_i | seq(S, S) | retarget(S, f) | transfer3d(S)

Search is evidence-gated beam search over G with margin-scored episodes;
every minted skill enters the Corpus as a claim with an envelope and a
falsifier. The machine stops merely tuning and starts *authoring* — under
exactly the adoption discipline that already out-tuned the engineer.

---

## Stage 2 — Core Architectural & Algorithmic Reinvention

**A1 — Seed-panel engine.** Mission scripts take (seed vector, perturbation
θ) as explicit inputs; a panel runner executes N members (parallel processes;
the sims are CPU-bound and independent), collects Φ per member, emits the
margin profile and its binomial bound. Complexity: O(N · T_mission); radius
search by binary refinement adds O(log(R/ε)) panels. The panel artifact
(seeds, outcomes, hash of each log) is itself replayable evidence.

**A2 — Gate migration calculus.** A boolean gate assert(Φ(seed₀)) becomes:

    assert( p̂ − sqrt(ln(1/δ)/(2N)) ≥ p_min )   at declared (δ, N, r)

with the old single-seed run retained as the deterministic smoke member.
Flaky-prone gates (mission bin-rate, V2 compensation) migrate first; cheap
structural gates (SR1 1.4e-14) stay deterministic — the calculus includes the
judgment of which claims are distributional by nature.

**A3 — Corpus schema and morphisms.** Serialize `epistemic.h` streams with
scope typing; loading into a new session verifies the hash chain and replays
provenance. T_{B→B'} implementation: prior injection into RLS covariance
(inflated), probation status, falsifier re-armed; measured deliverable — a
claim earned on UR5e (e.g., "servo-flex bootstrap round count = 3 suffices")
must reduce Panda discovery episodes measurably or be falsified there.

**A4 — Minting engine.** Beam over grammar G, beam width w, depth d ≤ 3;
each candidate costs one margin panel (small N screening, large N for
adoption); adoption only via the ledger evidence gate; falsified compositions
recorded forever (the search learns the dead ends as claims, not as lost
state).

**A5 — Coverage-aware certificates.** Envelope claims gain an excitation
coverage measure: the density of probed (q, q̇) space, published with the
certificate; the model-distrust fallback's trigger domain becomes the stated
complement. A certificate now reads: bound B over coverage C, fallback
elsewhere.

**A6 — The Dossier generator.** A machine-readable safety case compiled from
the Corpus: every active claim, its evidence, its falsifier, its margin
profile, its coverage — exportable, diffable, re-runnable. This is the
consumable surface C5 lacks.

---

## Stage 3 — Performance & Capability Leap Quantification

- **T1 (kills C1):** Harvester mission certified at N=100 panels:
  P(≥1 binned) ≥ 0.9 and P(≥2 binned) ≥ p̂ with δ=0.05, margin profile
  published for detector-σ inflation up to 2×. Proof pathway: binomial tails,
  panel artifact in repo.
- **T2 (kills C2):** One claim earned on UR5e, transferred through T,
  reduces Panda discovery cost ≥30% (episodes or wall-clock) vs cold start,
  ablation-controlled, N=20 panels per arm.
- **T3 (kills C3):** The machine mints a composite skill never taught (e.g.,
  deliver-then-stack in a relocated 3-D scene) via beam over G, adopts it
  through its own evidence gate, and the minted skill passes a margin panel.
  Provenance answers "who invented this" with a ledger trail.
- **T4 (kills C4):** Every safety certificate publishes coverage; a probe
  outside coverage demonstrably lands in fallback, gated.
- **T5 (kills C5):** `usk dossier` emits the machine-readable safety case
  for any mission run; an external script (no USK dependency) validates its
  hash chain and re-runs one sampled claim.

---

## Stage 4 — Intellectual Property & Defensibility Fortress

*(Strategy notes, not legal advice; counsel required before filings.)*

- **Patent candidates** (novelty checked against the cited literature, none
  of which combines these): (i) kinematic gravity-contract damage tripwire
  with invariant-signature-diff localization; (ii) servo-compliance bootstrap
  for model-free structure discovery; (iii) evidence-gated self-amendment
  with falsifier-at-birth ledger semantics; (iv) margin-profile certification
  of sensorimotor policies with replayable panels.
- **Defensive publication:** papers A–C already stake priority on the
  methods; arXiv timestamps are the cheap floor under any filing decision.
- **Trade secret:** protocol constants, failure taxonomy, and the tuning of
  the bootstrap rounds live in the repo; the *papers* disclose theorems and
  results, not the full constant tables — this split is deliberate.
- **Copyright/trademark:** the suite and dossier format; "USK Gauntlet" as
  the benchmark mark.
- **The moat that matters:** the Corpus. Methods can be reimplemented;
  a hash-chained archive of earned, falsifier-armed claims across bodies and
  missions cannot be copied without re-running the physics. Value compounds
  where replication cost lives.

---

## Stage 5 — Monetization Architecture (hardware-independent)

*(Scenario estimates, explicitly contingent on adoption; not promises.)*

- **P1 — Safety-case-as-a-service.** The Dossier generator sold to robot
  vendors/integrators facing machinery-directive and AI-act style audit
  demands: continuous, machine-readable, re-runnable safety cases instead of
  PDF binders. Unlock: T4+T5. This is the shortest path to revenue because
  the buyer consumes an artifact, not a stack.
- **P2 — Commissioning SDK.** "Attach the IMU, press discover": self-derived
  body models + identification for integrators of used/mixed fleets, where
  CAD is wrong or absent. Unlock: T2 (transfer shows compounding).
- **P3 — USK Gauntlet.** Public margin-certified benchmark + certification
  mark; the leaderboard requires panel artifacts, making single-seed claims
  visibly second-class. Positioning asset that prices the IP.
- **Valuation ladder (labeled scenarios):** research-artifact tier today →
  with T1–T5 gated and the dossier consumable, credible strategic-acquisition
  interest in the low millions → with 2–3 design partners consuming dossiers
  in production, an order above. Each rung is unlocked by a *gated* milestone,
  not by narrative.

---

## Stage 6 — Sequential Execution Blueprint

| WP | Deliverable | Validation | Effort | Risk | Value delta |
|----|-------------|-----------|--------|------|-------------|
| WP1 | Seed-panel engine + harvester/walker panels (N=30→100) | margin profiles + binomial bounds in repo, panel replay | 1–2 days | low | C1 falls: first distribution-certified claims |
| WP2 | Gate migration of the 5 flaky-prone gates to (p,δ,N,r) | old smoke member + new panel gate both green | 1 day | low | papers upgrade from anecdote to bound |
| WP3 | Corpus v1: serialize/load ledger, scope types, hash chain across sessions | cross-session provenance replay gate | 1–2 days | low | C2 falls: knowledge survives the process |
| WP4 | Transfer morphism + UR5e→Panda prior experiment | ≥30% discovery-cost reduction or falsified claim (both publishable) | 2 days | med | C2 fully falls: compounding measured |
| WP5 | Minting engine over skill grammar (beam ≤ depth 3) | T3 gate: uninstructed composite adopted + margin panel | 2–3 days | med-high | C3 falls: the machine authors |
| WP6 | Coverage-aware certificates | T4 gate | 1 day | low | C4 falls |
| WP7 | Dossier generator + external validator | T5 gate | 1–2 days | low | C5 falls: first consumable product |
| WP8 | Gauntlet public rules + panel-artifact leaderboard format | external re-run of one published panel | 1 day | low | pricing/positioning asset |

Order is chosen so every WP deposits evidence the next one consumes: panels
(WP1–2) make minting honest (WP5); the Corpus (WP3–4) is what the dossier
(WP7) exports.

---

## Stage 7 — Immediate First Actions & Go/No-Go

1. **Parameterize the mission scripts by explicit seed vector** (env/argv),
   verify two different seeds give different-but-deterministic runs.
   Go: bit-identical replay per seed. No-go: any hidden RNG source found →
   fix before panels mean anything.
2. **Run the first harvester panel, N=30, parallel.** Go: p̂(binned≥1) with
   its bound published in repo; the 2/7-vs-0/7 folklore replaced by a number.
3. **Migrate the V2 lying-camera gate to a panel gate.** Go: catch-rate
   bound ≥ 0.8 at δ=0.05, or an honest falsified claim that redirects WP5.
4. **Serialize the epistemic ledger with hash-chain verification across two
   processes.** Go: provenance replay in a fresh session.
5. **Draft the transfer-morphism spec** (probation-on-transfer semantics) and
   the UR5e→Panda experiment design with its falsifier named before running.

Success criterion for the whole stage: within WP1–WP3 the repo contains its
first *distribution-certified* claim and its first *cross-session* claim —
the two objects the current model cannot express at all.
