# Related work — verified citations and positioning

All identifiers verified online 2026-08-25.

## Closest prior art (paper B must cite and differentiate)

| Work | Venue / ID | Core mechanism | Delta vs. this work |
|---|---|---|---|
| **IMOP** — Zhang & Boularias, "One-Shot Imitation Learning with Invariance Matching for Robotic Manipulation" | RSS 2024, arXiv:2405.13178 | Learns invariant regions of state space with a neural predictor (trained offline on 18 RLBench base tasks), matches regions demo→test, computes EE pose analytically | Our frame inference is **fully analytic** — contact-segmented SE(3) trajectory invariants, **zero learned components, zero training corpus**. IMOP needs no per-task fine-tuning but does need its offline-trained predictor. |
| **TReF-6** — Ding, Wang & Fitzgerald (Yale), "Inferring Task-Relevant Frames from a Single Demonstration for One-Shot Skill Generalization" | arXiv:2509.00310 | Infers a single 6-DoF task-relevant frame from trajectory geometry (influence point), parameterizes a DMP; frame grounded semantically via VLM + Grounded-SAM | We infer **one frame per contact-delimited segment** (not one per task), select frames by an explicit contact>object>world preference order, and record ambiguity as ledger siblings with deterministic fork resolution. No VLM/vision dependency; no DMP — compiled contact-terminal programs. |
| **ManiLong-Shot** — "Interaction-Aware One-Shot Imitation Learning for Long-Horizon Manipulation" | AAAI 2026, arXiv:2512.16302 | Decomposes long-horizon tasks into interaction-aware primitives (VLM or rule-based), sequences them; real-robot validation | Same interaction-event decomposition instinct (our contact cuts outrank speed cuts); ours is rule-only and auditable, theirs has hardware validation and semantic breadth. Cite as the long-horizon comparison point. |

## Adaptive control (paper A builds on, does not claim novelty for)

- **Slotine & Li, "On the adaptive control of robot manipulators", IJRR 6(3):49–59, 1987** (DOI 10.1177/027836498700600303). The torque regressor τ = Y(q,q̇,q̈)Θ with linear-in-parameters constant Θ **is** the Slotine–Li parametrization. Paper A's contribution is the machinery around it: innovation-gated selective covariance resets, the declared-envelope safe halt with named reasons, causal payload-column gating, and the audit trail — not the parametrization.
- Safe adaptive control with formal guarantees (2024–26 literature to cite in related work):
  - Sinaei & Ebeigbe, "Safe Parameter Update of Nonlinear Adaptive Controllers" — QP-modulated parameter update law with RaCLF + CBF constraints, proofs of closed-loop stability and safe-set forward invariance; demonstrated on a UR10 in high-fidelity sim.
  - "Safe robust adaptive control under both parametric and nonparametric uncertainty" (Advanced Robotics, 2024, DOI 10.1080/01691864.2024.2315067) — RaCBF + GP-CBF.
  - "A General Safety Framework for Autonomous Manipulation in Human Environments" (arXiv:2412.10180) — safety shields; invariably-safe set = stopped robot per ISO 10218-2:2024. **Our halt-to-stop matches this notion of the invariably safe state; say so.**
  - "Formal Methods in Robot Policy Learning and Verification: A Survey" (arXiv:2602.06971) — cite for the verification landscape.
- Positioning sentence for paper A: prior safe-adaptive work guarantees stability/safety of the *update law* via CLF/CBF machinery; we instead guarantee a *behavioral contract* — the controller never acts on a parameter estimate outside a declared envelope, and every halt carries a named, replayable cause — which is weaker than Lyapunov safety but auditable end-to-end and empirically falsifiable (six documented bugs caught by the falsification tests).

## VSA layer (both papers, background)

- Kleyko, Rachkovskij, Osipov & Rahimi, "A Survey on Hyperdimensional Computing aka Vector Symbolic Architectures", Parts I & II, ACM Computing Surveys 55(6)/55(9), 2022–23 (arXiv:2111.06077, arXiv:2112.15424).
- Neubert, Schubert & Protzel, "An Introduction to Hyperdimensional Computing for Robotics", KI — Künstliche Intelligenz 33:319–330, 2019 (DOI 10.1007/s13218-019-00623-z).
- Position honestly: our L3 use of FHRR binding/bundling is standard; the only wrinkle worth one sentence is the fractional-power-encoding bandwidth rule (bandwidth = 2× tolerance band, from the sinc-zero analysis) — an implementation finding, not a theoretical contribution.

## Comparison table for paper B (fill from these facts, keep honest)

| | Training data | Per-task fine-tune | Learned components | Explainability / audit | Task classes shown | Hardware |
|---|---|---|---|---|---|---|
| IMOP | 18 RLBench tasks offline | none | invariant-region network | attention maps | 18 base + 22 novel RLBench | yes (sim-to-real) |
| TReF-6 | none for frame; VLM+SAM pretrained | none | VLM + Grounded-SAM grounding | interpretable frame | sim + real tabletop | yes |
| ManiLong-Shot | 10 short-horizon tasks | none | primitive policies + VLM | primitive sequence | 20 long-horizon (sim) + 3 real | yes |
| **This work** | **none** | **none** | **none** | **append-only fact ledger, named refusals, bit-exact replay** | pick-place, stacking (2-D lab; 3-D arm deliveries) | **no — sim/host-reference only** |

We win on training-data/learned-components/audit; we lose on demonstrated task breadth and hardware. State both plainly.
