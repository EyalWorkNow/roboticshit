# USK → Falsificationist Robotics: a paradigm master plan

The plan below follows the requested structure. One standing rule survives from
the project's own charter and from the prompt's truth-commitment clause: every
radical claim here arrives with the test that would kill it. That discipline is
not a limitation on the revolution — it *is* the revolution.

---

## 1. Deep Diagnostic of the Existing Model

**What USK is today.** A deterministic, bit-replayable sensorimotor engine:
torque-space linear-in-parameters identification (Slotine–Li class) over
*hand-authored* analytic body models; innovation-gated selective covariance
resets; declared validity envelopes with named halts; an append-only fact
ledger; one-shot task compilation from a single demonstration; skill and
terrain memory; self-scheduled practice. Externally validated against a
foreign engine (MuJoCo), a real manufacturer robot model (UR5e), real contact
grasping, and a mobile field mission — with published negative results.

**Core assumptions (each a future fault line):**
- A1 *Structure is given.* The regressor's shape — which links, which axes,
  which columns — is authored per body. Measured consequence: an irreducible
  structural residual (~2.7 N·m) on the real UR5e that no added column fixed.
- A2 *Sensors are trusted at declaration.* Perception enters with a declared
  σ; the σ=1 cm fruit detector alone pinned harvest success at 30–40%.
- A3 *Competence is authored.* Every recovery rule the system owns
  (yaw-held calibration, tactile ground referencing, size-aware closing…)
  was discovered by an external engineer running instrumented experiments.
  The intelligence that debugged the robot lives outside the robot.
- A4 *Safety is statistical.* "0/50 false halts" is an empirical rate over a
  seed set, not an invariant of the closed loop.
- A5 *Skills are snapshots.* Parameter blocks inject on re-encounter; they do
  not compose, retarget, or transfer across bodies.
- A6 *Rigid bodies, known topology class, torque access.* The scope
  boundaries, honestly declared.

**What is already unusual and must be preserved at all costs:** bit-exact
replay, falsifying tests as the unit of knowledge, named refusals, negative
results kept. No competing framework — learned or classical — offers this
audit surface. It is the moat.

## 2. Paradigm Gap Analysis

The distance to a genuinely field-redefining standard decomposes into five
barriers, ordered by depth:

| Barrier | Today | Revolutionary standard |
|---|---|---|
| **Structural** | model class authored per body | the machine *derives* its own body's equations from raw interaction |
| **Epistemic** | sensor trust declared | sensor trust *earned, quantified, and revocable* by the machine's own cross-examination |
| **Deliberative** | recovery rules engineered externally | the machine runs its own instrumented experiments and adopts rules through the same gate discipline |
| **Formal** | safety as empirical rates | safety as runtime-monitored certificates derived from the identified model |
| **Semantic** | skills as parameter snapshots | a typed, composable skill calculus with envelope propagation |

The unifying gap: USK is an adaptive controller *with* an audit trail. The
paradigm on the far side is a **self-constituting physical epistemology** — a
machine whose model class, sensor trust, competence, and safety claims are all
*products of its own gated inquiry*, with the ledger as the single substrate.
Call the paradigm **Falsificationist Robotics**: the robot as a working
Popperian scientist of its own body and world.

## 3. Revolutionary Redesign Principles

**P-I. Structure is a hypothesis, not an input.**
Violated convention: all of classical adaptive control (Slotine–Li onward)
assumes known kinematic/dynamic structure and identifies only parameters.
Justification for the violation: our own measured structural residual is the
dominant error on a real body, and no parameter column can express it. The
kinematic tree — number of links, joint axes, topology — becomes a ledger
object with evidence, falsifiers, and revision events, discovered by the
already-gated primitives (L1 coherence attribution → which actuator moves
what; screw fitting → axis and joint type; self-measured geometry).

**P-II. Sensors are defendants; physical contact is the court.**
Violated convention: calibrate, then trust. Replacement: every information
channel carries an *earned* error model, continuously cross-examined against
channels grounded in force and contact (touch, finger encoders, torque
residuals — channels whose failure is self-evident). A camera whose claims
stop matching fingertip reality is quarantined *by name*, exactly like a
degraded motor. Open-source perception of any provenance becomes safely
usable because it never enters the trust core.

**P-III. Competence must be self-authored.**
Violated convention: robot competence comes either from human engineering or
from opaque end-to-end learning. Both are rejected. Replacement: the
instrumented debug loop that an engineer ran by hand (hypothesize → probe →
measure → adopt rule → add gate) is formalized as the machine's own outermost
loop: a search over a bounded DSL of control-rule amendments, where adoption
requires a passed falsification gate and every adopted rule carries its
provenance. Not black-box learning — *auditable self-experimentation*.

**P-IV. Certificates over statistics.**
Violated convention (from the empirical-robotics side): safety claims as
success rates. Replacement: from the identified model with interval-valued
parameters, synthesize runtime barrier conditions whose satisfaction is
monitored every tick; "the controller never acts outside its declared
envelope" becomes a machine-checked invariant with a named breach path.
This meets the safe-control literature (CBF/CLF) on its own terms while
keeping the audit trail it lacks.

**P-V. One ledger, one calculus, all timescales.**
Everything above lives in a single formal object. Define the **epistemic
ledger calculus**: a claim is a quadruple ⟨proposition, evidence, falsifier,
scope⟩; operations are *assert* (with evidence), *fork* (sibling hypotheses),
*falsify* (a falsifier fires), *scope-restrict* (envelope narrowing), and
*graduate* (probationary → load-bearing). Parameters, structure, sensor
trust, adopted rules, skills, and task programs are all claims in this one
calculus. This is the new formalism the paradigm stands on: knowledge
representation for machines whose every belief is executable-testable.

## 4. Technical Transformation Roadmap

**Phase A — Self-derived body models (the crown jewel).**
*New machinery:* a spatial (6-D) recursive-Newton–Euler **generator**: given a
discovered tree (links, joint screws, self-measured geometry), emit the exact
linear-in-parameters regressor for that tree — inertial, first-moment,
gravity, friction, rotor columns per discovered link — replacing every
hand-written planar special case.
*New theory to state and prove:* an identifiability lemma — under persistent
excitation and the coherence/screw probe battery, the discovered tree's
regressor span coincides with the true tree's up to the standard base-parameter
equivalence classes; structure errors manifest as irreducible residual, which
is precisely the falsifier that triggers re-probing.
*Gates:* SD1 full 6-DOF UR5e, zero per-robot code, res < 0.5 and discovered
axes within 2°; SD2 same binary on a second body (Panda); SD3 sabotage — a
locked joint or bent link is *discovered*, re-derived, and re-enveloped, with
the revision named on the ledger.

**Phase B — Perception on probation.**
*New machinery:* per-channel error posteriors estimated from contact-grounded
outcomes (did touch fire where vision claimed? did finger travel match claimed
size?); channels carry ⟨bias, σ, drift⟩ intervals with graduation and
quarantine thresholds. Closed-loop visual servoing through the probationary
channel for terminal approach (the loop averages what the open-loop pipeline
cannot).
*Gates:* the harvester ≥6/7 engine-verified (from 1–2/7); an injected
detector bias is detected, quantified, compensated or refused, with evidence
cited in the halt text.

**Phase C — Self-experimentation executive.**
*New machinery:* the amendment DSL (parameter retuning, phase reordering,
gating-threshold moves, probe insertion — the exact moves used manually in
this project's own history, now enumerable); an experiment scheduler that
spends idle time reproducing its own failures under instrumentation; adoption
only through a gate.
*Gates:* seed the system with a deliberately de-tuned grasp stack; within N
autonomous experiments it recovers ≥80% of the hand-tuned success rate, and
every adopted amendment carries a provenance entry and a regression test it
wrote for itself.

**Phase D — Certificates.**
*New machinery:* interval propagation from RLS covariance to Θ-intervals;
barrier-function synthesis for envelope invariants; a verified runtime monitor
(small enough to audit by hand).
*Gates:* adversarial perturbation sweep with zero unmonitored violations;
every violation path ends in a named halt whose cited barrier is the one that
fired.

**Phase E — Skill calculus.**
*New machinery:* skills as typed, frame-relative programs with declared
envelopes; composition operators (sequence, mirror, retarget, body-transfer
via the Phase-A shared structure language) with envelope propagation rules.
*Gates:* a skill taught by dragging in the 2-D lab executes on the 3-D arm
and then on the discovered-model UR5e, unmodified.

**Impact metrics (paradigm-level, not incremental):** minutes-to-competence
on an unseen body with zero authored structure; fraction of load-bearing
beliefs carrying live falsifiers (target: 100%); mean time from injected
fault to *named* diagnosis; cross-body skill transfer rate; and the audit
metric no one else can report at all — full replay determinism.

## 5. Risk & Orthodoxy Confrontation Matrix

| Orthodoxy | Its claim | Our confrontation | Mitigation |
|---|---|---|---|
| Scaling-first robot learning | competence comes from pretraining corpora | zero-corpus competence with a full audit trail; we publish the comparison table honestly (they win breadth today; we win provenance, determinism, data-freedom) | position as complementary; benchmark both on the falsification gauntlet |
| Classical adaptive control | structure is known a priori | structure as hypothesis (P-I) with an identifiability lemma, not hand-waving | keep the classical case as a provable special case |
| Perception engineering | calibration establishes trust | trust is earned and revocable at runtime (P-II) | quantitative: earned-σ converges to declared-σ for an honest sensor — the framework costs nothing when orthodoxy is right |
| End-to-end RL | differentiate through everything | self-experimentation restricted to an auditable DSL (P-III) | concede optimality losses; sell the audit trail to the safety-critical market RL cannot enter |
| Peer-review conservatism | one contribution per paper, no negative results | we ship negative results as first-class (already practiced) | split into the A/B/C paper series already drafted; workshops first |
| Safety community | only Lyapunov-style proofs count | certificates (P-IV) meet them halfway; the ledger adds what proofs lack — runtime provenance | co-author with a verification group; formalize the monitor in a proof assistant later |

**Honest risk register:** structure discovery may hit identifiability walls on
closed kinematic loops (declare scope: trees first); probationary perception
needs enough contact events to converge (quantify sample complexity); the
amendment DSL risks being too weak to matter or too broad to audit (start
minimal, grow only through gates); certificates from interval-RLS may be
conservative (report the conservatism, don't hide it).

## 6. Internationalization & Adoption Architecture

1. **The paper series.** A (safe adaptive identification — drafted), B
   (analytic frame inference — drafted), C (*structure discovery*: the SD1–SD3
   result — the flagship, RSS/Science-Robotics tier), D (perception on
   probation), E (the ledger calculus as a formal system).
2. **The USK Gauntlet as a public benchmark.** Release the falsification-gate
   battery as a standard any controller can be run against: envelope honesty,
   fault naming, replay determinism, sabotage recovery. Leaderboards measure
   what nobody currently measures. A benchmark defines a field.
3. **The envelope manifest as an open standard.** A machine-readable
   declaration of what a controller claims, in which scope, with which
   falsifiers — proposed as an interchange format (the safety-certification
   world is actively searching for exactly this).
4. **Open source with bit-exact reproducibility** — already the repo's
   calling card; every paper claim regenerable by one command (`exam/`).
5. **Community on-ramp:** MuJoCo Menagerie integration (one adapter per
   robot), the browser labs as zero-install demonstrations, the Hebrew/English
   progress log as an unusually honest lab notebook.

## 7. First Concrete Artifacts

Immediate, in order:

1. **`include/usk/spatial_rne.h`** — the tree-generic 6-D RNE and regressor
   generator (Phase A's engine). Gate: reproduces the hand-written planar
   columns exactly on the 3R chain (regression), then SD1.
2. **The identifiability lemma, stated precisely** (paper C, §3): probe
   battery ⇒ tree recovery up to base-parameter equivalence; structural error
   ⇔ irreducible residual (the falsifier).
3. **Ledger-calculus schema v1** — the ⟨proposition, evidence, falsifier,
   scope⟩ quadruple with assert/fork/falsify/scope-restrict/graduate, as a
   C++ header + a one-page formal definition; migrate sensor-trust entries
   first.
4. **Probation estimator** — closed-form posterior for detector bias/σ from
   touch-grounded grasp outcomes; wire into the harvester; re-run the mission
   (target ≥6/7 with servoing).
5. **SD1 protocol** — the exact babble/probe schedule, acceptance thresholds,
   and sabotage variants, written before the code (the falsifier precedes the
   claim — house rule).

Artifact 1 begins the crown jewel; artifact 4 delivers the fastest visible
win; artifact 3 makes the paradigm's substrate real.
