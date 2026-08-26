# USK v2 — what would make this genuinely groundbreaking

An honest read of where the project stands, what its own experiments exposed,
and the two bets that would move it from "excellent engineering" to
"a result nobody else has". Every item keeps the house discipline: a
falsifying gate before the claim.

## Where the intelligence actually lives today (the honest diagnosis)

Our own runs exposed it:

1. **The model class is hand-written per body.** The planar-3R+yaw regressor is
   authored; the UR5e run needed a hand-picked planar subspace and still left a
   structural residual (~2.7) that no added columns fixed (measured, ablated).
   The robot identifies *parameters*; a human still supplies *structure*.
2. **Perception is declared, not earned.** The fruit detector is a stand-in
   with σ=1 cm, and that single centimeter is exactly what pinned the harvester
   at 30-40% per-fruit (measured: success tracked lateral centering).
3. **The executive is authored.** The ~20 instrumented debug iterations that
   made the harvester work were *engineering from outside the robot*. The
   watermelon-seed rule, the tactile ground reference, the elbow-up rule — the
   robot could not have found these; we did.
4. **Skills are snapshots, not a language.** Payload parameters inject on
   re-encounter, but skills don't compose, retarget, or transfer bodies.
5. **Safety is a behavioral contract, not a certificate.** "0/50 false halts"
   is statistics, not proof.

## Bet 1 — the robot derives its own body model (structure discovery)

**The claim to own:** *plug USK into any torque-controlled robot; within
minutes it discovers its own kinematic structure, auto-generates its own
dynamics regressor, identifies it, and declares its own safety envelope —
all auditable, no pretraining, no per-robot code.*

We already hold every ingredient, gated: L1 coherence attribution (which
actuator moves what), `fit_screw` (joint axis + type from raw motion),
LengthCalib (self-measured geometry), torque-space RLS (identification once
structure is known). What's missing is the middle: **generate the regressor
from the discovered tree** — a spatial (6-D) recursive Newton-Euler over an
arbitrary discovered kinematic chain, emitting one inertial/first-moment/
gravity column set per discovered link, instead of our hand-written planar
version.

Gates that would make the claim real:
- **SD1**: full 6-DOF UR5e (no planar subspace, no hand-entered axes):
  babble → discovered tree matches the manufacturer's (axes within 2°,
  lengths within 5 mm) → auto-generated regressor tracks with res < 0.5.
- **SD2**: the SAME binary on a second body (e.g. Franka Panda from the
  Menagerie) with zero code changes.
- **SD3**: sabotage honesty — a locked joint or a bent link is *discovered*
  (structure re-probe fires when innovation persists) and the envelope
  re-declared, with the change named in the ledger.

This is the deepest one-line upgrade: it removes the last human-authored
physics and makes "no pretraining" true at the level of *structure*, not just
parameters. It is also a publishable result on its own.

## Bet 2 — perception on probation (the camera earns trust)

**The claim to own:** *open-source perception is welcomed but never trusted:
every perception module runs as a declared sensor with an error model that the
robot itself continuously falsifies against physical ground truth (touch,
finger encoders, force residuals) — and control loops close through
perception continuously, not open-loop.*

Two halves:
- **Visual servoing closes the loop.** The harvester's 30-40% is an open-loop
  align-then-grasp under σ=1 cm noise. Servo on the *live* detector estimate
  during the final 20 cm (the loop averages the noise) and per-fruit success
  should jump to 90%+. Gate: same mission, ≥6/7 engine-verified.
- **The robot audits its camera.** Every grasp outcome (touch fired where
  vision said the fruit was? finger travel matched the claimed size?) is a
  labeled sample of the detector's real error. The ledger accumulates a
  measured error model per perception source; declared σ is replaced by
  *earned* σ; a degrading camera triggers a named quarantine, exactly like a
  degrading motor. Gate: inject a biased/drifting detector — the robot
  detects, quantifies, and compensates or refuses, with the evidence cited.

No one ships this: everyone either trusts the perception stack or fine-tunes
it. A robot that *runs falsification tests on its own camera* is a new kind of
honest autonomy — and it composes with any open-source model (SAM, grounded
detectors, FoundationPose) because they stay outside the trust core.

## Supporting upgrades (each one gated, ranked)

3. **Skill algebra.** Compiled programs become composable objects: sequence,
   mirror, retarget-frame, and body-transfer (via Bet 1's shared structure
   language). Gate: a skill taught on the 2-D lab executes on the 3-D arm.
4. **Self-directed curriculum.** Generalize self-practice from parameters to
   *tasks*: the robot reads its own scoreboard (grasp success by size, halt
   causes) and invents practice episodes for the weakest bin. Gate: after N
   autonomous practice runs, the weakest bin's success provably rises with no
   operator input.
5. **Runtime certificates.** Derive control-barrier conditions from the
   identified model + declared envelope so "never acts outside the envelope"
   becomes a monitored invariant, not an empirical rate. Gate: adversarial
   perturbation sweep — zero barrier violations, or a named halt.
6. **Interval honesty everywhere.** Every identified quantity carries its
   uncertainty (mass 0.48±0.11), every decision gates on the interval, every
   refusal cites it. Gate: decisions flip correctly when intervals widen.

## What NOT to do

- No end-to-end policy learning that trades auditability for scores; the
  entire moat is that every behavior has a *reason on the ledger*.
- No claim past the gates: sim-only stays labeled sim-only; declared sensors
  stay labeled declared until they graduate through the probation pipeline.

## Order of execution

1. Bet 1 SD1 (self-derived UR5e) — the crown jewel, mostly buildable from
   existing gated pieces.
2. Bet 2 visual servoing on the harvester (fastest visible win: 30%→90%).
3. Bet 2 perception probation ledger.
4. SD2/SD3, then skills/curriculum/certificates.
