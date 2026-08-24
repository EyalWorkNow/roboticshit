# Universal Sensorimotor Kernel (USK)
## Architecture and Engineering Specification, v1.0

**Status:** implementable specification. Target team: 4 engineers, day-one start.
**Register:** technical report. No performance numbers are asserted that have not been measured; all latency figures are *budgets* (design targets), not benchmarks.

---

## 1. Terminology Correction and Honest Scope Statement

The brief calls this system a "foundation model." That term is a category error here. A foundation model derives capability from large-scale pretraining: its prior is stored in weights fitted to a corpus, and generalization is interpolation in the span of that corpus. This system has **no corpus, no pretraining, and no learned weights**. Its prior is stored in *explicit mathematical structure*: the geometry of rigid-body motion, online-identified plant models, a gradient-free symbolic binding algebra, and a compiled constraint program. We therefore name it the **Universal Sensorimotor Kernel (USK)** and use that term exclusively.

"Universal" is likewise scoped: USK is universal over tasks expressible as sequences of frame-relative geometric constraints on rigid or near-rigid bodies, executed by actuators whose sensorimotor coupling is identifiable within a bounded exploration budget. It is **not** universal over tasks requiring semantic perception, deformable-object modeling, or dynamics faster than its identification loop. Section 10 states plainly which claims of the original brief this design does not achieve.

---

## 2. Core Thesis: Where the Prior Lives When There Is No Dataset

Sample efficiency is not achieved by more data; it is achieved by relocating the prior from learned weights into explicit structure. One demonstration carries on the order of 10³–10⁵ useful bits (a few thousand pose/force samples, heavily correlated). No mechanism can extract from it more task knowledge than it contains *plus* what the priors contribute. USK's design discipline is therefore:

> **Every capability must be traceable either to a named prior in the Prior Manifest (§3) or to information demonstrably present in the single demonstration. Anything else is a hallucinated capability and is listed as such in §10.**

The prior is relocated into four places:

1. **Geometry.** Rigid-body motion lives on SE(3); trajectories have differential invariants; tasks are quotients of trajectories by symmetry groups. This replaces millions of demonstrations of "the same task in different places."
2. **Causality and continuity.** Actions precede effects within bounded latency; physical signals are band-limited; energy is bounded. This is what makes online system identification well-posed.
3. **Algebra.** A Vector Symbolic Architecture provides one-shot, gradient-free binding of symbols to geometric content, with analytically known capacity. This replaces gradient-trained associative memory.
4. **Identification.** What is *not* assumed (kinematic parameters, sensor semantics, gearing, mass) is estimated online by recursive estimators with explicit confidence. This replaces embodiment-specific pretraining.

Generalization in USK is **quotienting, not interpolation**: an invariant extracted from one demonstration transfers exactly to every situation related by the symmetry group it was quotiented over — and fails, detectably, on situations that are not (§C7, §10.2).

---

## 3. Enumerated Prior Manifest

Every prior the system embeds. Each layer ships a machine-readable copy of the rows it consumes (`priors.manifest.json`, schema in §4 cross-cutting requirements). Nothing outside this table may be assumed by any component; code review enforces this.

| ID | Prior | Formal content | Consumed by | What breaks if false |
|----|-------|----------------|-------------|----------------------|
| P1 | Rigid-body kinematics | Poses ∈ SE(3); composition is the group product; velocities ∈ se(3) | L2, L4, L7 | Deformables, fluids, granular media: invariants meaningless |
| P2 | Temporal continuity / band-limit | Physical signals band-limited below f_max (config: 50 Hz default); no teleportation | L0, L1, L2 | Impulsive events aliased; discontinuity detectors misfire |
| P3 | Causality with bounded latency | Effect of action a(t) appears in sensors within (0, τ_max]; τ_max config default 250 ms | L1 | Sensor–actuator coupling unidentifiable (e.g., very slow thermal plants) |
| P4 | Local smoothness of sensorimotor map | s = f(a) is C¹ on the explored neighborhood; Jacobian exists a.e. | L1, L7 | Hard hybrid dynamics (gear backlash, stiction) violate locally; handled as mode switches, else identification biased |
| P5 | Quasi-static / bounded-drift plant | Plant parameters drift slower than rate ρ_max (declared in §8) | L1, L7 | Faster drift ⇒ adaptive-control error bound void |
| P6 | Energy boundedness & passivity of environment | Environment does not inject unbounded energy | L7 | Active/adversarial environments break passivity-based stability |
| P7 | Contact = unilateral constraint + Coulomb-cone friction | Point/patch contact, μ ∈ [μ_min, μ_max] declared | L2, L4, L7 | Adhesion, deformable/sticky contact: force invariants wrong |
| P8 | Object persistence & rigid co-motion | Feature points moving with a common SE(3) motion belong to one body | L2 | Articulated bodies need per-link clustering; non-rigid: no objects at all |
| P9 | Noise model | Sensor noise zero-mean, bounded covariance, declared per channel after L1 typing | L1, L2 | Heavy-tailed / adversarial noise ⇒ estimator divergence (gated by NIS test) |
| P10 | Symmetry catalogue | Candidate task symmetries: SE(3) frame change, uniform scale, time reparameterization, permutation of redundant DOF | L4, L6 | Task not invariant under attributed group ⇒ wrong generalization (detected per C7) |
| P11 | VSA random-basis prior | i.i.d. random hypervectors are quasi-orthogonal in dimension D; binding/bundling algebra of §5.4 | L3, L5 | None physical; capacity limit is analytic (§5.4) |
| P12 | Low intrinsic control dimensionality | Compensable manifold dimension ≤ 12 (config) | L1 | Hyper-redundant/continuum robots exceed budgeted exploration |
| P13 | Demonstration well-formedness | The demo is a successful execution, kinesthetic or teleoperated, sensed by the same channels available at execution time | L4 | Failed or occluded demos compile into wrong facts (contradiction detector is the backstop) |
| P14 | Safety envelope existence | Operator declares hard limits (workspace box, force/torque/velocity ceilings) before first actuation | L0, L1, L8 | Without it, babbling is unsafe; system refuses to actuate. This is the ONE mandatory configuration input. |

P14 is deliberately in tension with C2's "no configuration file": USK requires exactly one declaration — hard safety limits — because no amount of mathematics can infer what is safe to break. Everything else is inferred.

---

## 4. Layered Architecture

Conventions used for every layer:

- **State** — variables owned; all preallocated (no allocation in the RT loop).
- **Update** — equations, referencing §5 numbering.
- **Complexity** — per control tick unless stated.
- **CUDA** — parallelization strategy; details in §7.
- **Budget** — worst-case per-tick latency budget in µs, on the 1 kHz control tick (1000 µs period; end-to-end perception→actuation p99 target < 5000 µs including sensor transport, §7.7).
- **Failure modes** — enumerated, each with detection + response.

Cross-cutting requirements (all layers):
1. Each layer ships `priors.manifest.json` listing the P-IDs it consumes (§3).
2. Each layer has a fixture harness: recorded input traces + golden outputs, bit-exact (determinism contract, §7.6).
3. No layer holds state across a task episode except L5 (Fact Ledger). Enforced by an episode-reset API that zeroes every layer's pools; a checksum over non-L5 state after reset must equal the boot checksum.

---

### L0 — Transport and Typing

**Role.** Hot-plug ingestion of uninterpreted numeric channels; timestamping onto a common clock; jitter compensation; hard safety envelope enforcement on the actuator path.

**State.**
- Per channel c: lock-free SPSC ring buffer `Ring<float, N_c>` (N_c sized for 2 s at declared rate); channel descriptor `{rate_hz, dim, bounded:[lo,hi] | unbounded, discrete|continuous}` — the *only* typing permitted by C2.
- Per channel clock model: affine map t_host = α_c·t_dev + β_c, with RLS estimator state (P_c ∈ ℝ²ˣ², θ_c ∈ ℝ²).
- Safety envelope: per-actuator clamp table + global workspace box + E-stop latch (from P14).

**Update.**
- Clock: RLS (Eq. 5.6) on (t_dev, t_arrival) pairs; jitter compensated by resampling each channel to the 1 kHz tick with a 4-tap Farrow fractional-delay interpolator (linear phase, group delay accounted in τ_max of P3).
- Typing: over the first T_type = 10 s of passive observation: rate = median inter-arrival; dim from transport frame; bounded iff empirical range stable under doubling of window; discrete iff support cardinality < 32.
- Safety: every outgoing actuator sample x → clamp(x, lo, hi); commanded twist checked against workspace box via 1-step forward prediction; violation ⇒ latch E-stop, notify L8.

**Complexity.** O(Σ dim_c) per tick; trivially memory-bound.

**CUDA.** Host-pinned staging buffers, async H2D copies on a dedicated high-priority copy stream; resampling as one fused kernel over all channels (one block per channel, threads over dims). The E-stop clamp runs **redundantly on host CPU** — safety must not depend on GPU liveness.

**Budget.** 120 µs (copy + resample + clamp).

**Failure modes.**
| Failure | Detection | Response |
|---|---|---|
| Channel silent > 5× period | watchdog per ring | mark stale; publish dropout flag to L1/L8 |
| Clock model divergence | RLS residual > 5σ | re-init clock RLS; flag channel latency-unreliable |
| Ring overflow | write index overrun | drop-oldest; count published; > 1% ⇒ L8 anomaly |
| Actuator cmd out of envelope | clamp hit | clamp + event to L8; 3 hits/s ⇒ safe halt |

---

### L1 — Embodiment Self-Identification

**Role.** From uninterpreted channels, recover: which channels are actuators' reafference vs exteroception, the compensable workspace dimensionality, and a local inverse model (Jacobian) with confidence — via safe exploratory excitation. This implements the Philipona/O'Regan program with engineering teeth.

**State.**
- Excitation schedule state: per actuator i, orthogonal multisine phase set Φ_i (frequencies coprime across actuators, all < f_max/4), plus PRBS fallback for discrete actuators; energy ledger E_spent ≤ E_max.
- Delay estimates d_ci per (channel, actuator): argmax of normalized cross-correlation over lags (0, τ_max].
- Cross-covariance accumulator C_sa ∈ ℝ^{n_s×n_a} (delay-compensated), plus auto-covariances.
- Jacobian blocks Ĵ_k ∈ ℝ^{m_k×n_a} per identified sensor group k, each with RLS state (θ, P, λ) (Eq. 5.6) and confidence γ_k = 1/tr(P).
- Compensable dimension estimate d̂ with confidence interval.

**Update.**
1. **Excitation.** Command a_i(t) = Σ_j A_ij sin(2πf_ij t + φ_ij), amplitudes ramped from 1% of envelope, doubling only while all safety margins > 50% and E_spent < E_max. Every ramp step is reversible (P14 enforced by L0).
2. **Coupling discovery.** A channel is *coupled* to actuator i iff its coherence with a_i at the private frequencies f_ij exceeds threshold (χ² test at declared false-alarm rate 10⁻³). Frequency-tagging gives per-actuator attribution without ever decoupling by turning actuators off.
3. **Dimensionality.** d̂ = numerical rank (SVD, tolerance from noise floor of P9) of the delay-compensated cross-covariance C_sa — the rank of the sensorimotor coupling, i.e., the dimension of the compensable manifold (Philipona-style: dim(action⊕sensation manifold) − dim(sensation-only manifold)). Mutual-information screening (histogram MI, 32 bins, only on channels that pass coherence) guards against purely nonlinear couplings invisible to covariance; MI-positive/coherence-negative channels are flagged "nonlinear coupling, local linearization only."
4. **Jacobian.** For each coupled group: RLS on δs = Ĵ δa (Eq. 5.6), forgetting λ = 0.995, covariance-reset on NIS breach. Runs **continuously for life**, including during task execution (this is the C4 re-identification loop).
5. **Degradation contract.** After budget (T_explore, E_max): channels neither coherent nor MI-positive are published `UNIDENTIFIED` with the evidence (coherence, MI, energy applied). They are excluded from control and from invariant extraction; L8 reports them. No silent use.

**Complexity.** Coherence: FFT per channel per 1 s window, O(N log N) off the RT path. RLS: O(n_a²) per sensor group per tick.

**CUDA.** All-channel FFTs batched (cuFFT-equivalent via cuBLAS not available — use CUB-based radix FFT kernel or precomputed DFT GEMM at the fixed excitation frequencies, which is cheaper: coherence needs only ~16 known frequencies ⇒ Goertzel per channel, one thread per (channel,freq)). RLS blocks batched via cuSOLVER `potrfBatched`/`potrsBatched` (§7.4). SVD of C_sa: `gesvdj` on demand (non-RT).

**Budget.** RT-path share (RLS + Goertzel accumulation): 150 µs. SVD/MI on the non-RT stream.

**Failure modes.**
| Failure | Detection | Response |
|---|---|---|
| Actuator with no sensory consequence | fails coherence & MI after full budget | `UNIDENTIFIED`; excluded; reported |
| Hidden coupling (two actuators, shared gear) | rank(C_sa block) < n_a | publish coupled-group; control treats group jointly |
| Nonlinear-only coupling | MI⁺/coherence⁻ | local Jacobians only; global claims suppressed |
| Drift beyond ρ_max | RLS innovation NIS > χ²₀.₉₉₉ persistently | L8 anomaly: out-of-envelope halt (§8) |
| Backlash/stiction (P4 violation) | sign-dependent residual bimodality | fit two-mode Jacobian (per direction); if > 2 modes, flag |

---

### L2 — Geometric Substrate

**Role.** Maintain SE(3) state for the end-effector-equivalent frame and for every rigid feature cluster ("proto-object"); on-manifold filtering; contact/force estimation; construction of object-relative frames.

**Honesty note (feeds §10.5).** Without pretrained perception, a "proto-object" is *a cluster of exteroceptive features that co-move rigidly* (P8). If the sensor suite yields point features (depth camera, tactile array, fiducials), clustering works. A bare monocular RGB stream without any feature-yielding front end gives L2 nothing; the degradation contract of L1 will report it as usable only for coarse coherence, and tasks requiring object frames from that sensor are refused at compile time (L6 precondition failure), not silently attempted.

**State.**
- Per tracked frame f: X_f = (R_f, p_f) ∈ SE(3), twist ξ_f ∈ ℝ⁶, right-invariant error covariance Σ_f ∈ ℝ⁹ˣ⁹ (pose) ⊕ ℝ⁶ (twist) — stored fp64.
- Feature-to-cluster assignment table; per-cluster rigidity residual.
- Generalized-momentum observer state r̂ ∈ ℝ^{n_a} (Eq. 5.9) for contact/interaction force; identified gravity regressor ĝ(θ_dyn) from L1's slow parameter RLS.
- Contact set: {(cluster_i, cluster_j, contact frame C_ij, force estimate f̂_ij ∈ friction cone check)}.

**Update.**
- Propagation/correction: Right-Invariant EKF on SE(3) (Eqs. 5.2–5.5): X⁺ = X · Exp(ξ Δt + ½ν), correction in the Lie algebra with left-trivialized Jacobians. RIEKF chosen over quaternion EKF for its state-independent error propagation (better consistency, no fake observability).
- Clustering: incremental rigid RANSAC over feature pairs; cluster split when rigidity residual > 3σ for 50 ms (articulation detection: split spawns a joint hypothesis — revolute/prismatic — fit by screw-axis regression, Eq. 5.10).
- Contact detection: momentum-observer residual ‖r̂‖ crossing (CUSUM, Eq. 5.11) AND/OR tactile channel event. Contact frame C_ij: origin at estimated contact centroid, z along estimated normal (from approach twist and force direction).
- Object-relative frames: every tracked pose republished relative to every cluster frame lazily (computed on demand by L4/L6/L7; only the world→cluster transforms are maintained).

**Complexity.** O(#frames) RIEKF updates of fixed small size (15-state each); clustering O(#features · #clusters) per vision-rate tick (30–60 Hz, off the 1 kHz path).

**CUDA.** RIEKF per frame = batched small dense algebra: 15×15 covariance ops via one warp per frame (registers + shuffle reductions); Exp/Log maps as device functions with the fp64 policy of §7.5. Clustering on the vision-rate stream (medium priority), one block per cluster.

**Budget.** 180 µs on the 1 kHz path (propagation + momentum observer + contact CUSUM for up to 16 frames). Vision-rate correction amortized off-path, fused into the tick via the CUDA-Graph double-buffer (§7.3).

**Failure modes.**
| Failure | Detection | Response |
|---|---|---|
| Filter inconsistency | NIS out of χ² band | covariance inflation; persistent ⇒ L8 anomaly |
| Cluster starvation (occlusion) | #features < 3 | freeze frame with growing Σ; L6 monitors see the inflated Σ and hold if precision required |
| Wrong articulation model | screw-fit residual high | demote to free body; fact about joint gets scope-narrowed (L5) |
| Force estimate biased (unmodeled dynamics) | residual bias test vs zero in free space | recalibrate observer gains from L1 dyn params; else widen force confidence |

---

### L3 — Symbolic Binding (VSA Substrate)

**Role.** One-shot, gradient-free association of symbols (entity IDs, relations, event types) with geometric content; similarity queries under noise; the encoding used by the Fact Ledger and Task Compiler.

**State.**
- Dimension D = 8192 (config up to 16384). Representation: FHRR (complex phasors, stored as fp32 phase) for content needing fractional-power encoding of continuous values; bipolar {−1,+1} (bit-packed, 1 bit/component) for discrete role–filler structures.
- Item memory M ∈ D×N (N ≤ 4096 symbols), seeded deterministically (Philox counter RNG, §7.6).
- Basis vectors: per continuous dimension of se(3) and per scalar invariant, one random unit phasor vector for Fractional Power Encoding (Eq. 5.12).

**Update / operations.**
- bind(x,y): elementwise complex multiply (FHRR) or XOR (bipolar). Self-inverse / exact unbind.
- bundle(x₁..x_k): normalized sum (FHRR) / majority (bipolar).
- permute(x): fixed deterministic permutation (sequence/role marking).
- encode_pose(X): FPE of the 6 Log-coordinates of X (Eq. 5.12), bound with role vectors — giving similarity that decays smoothly with geodesic distance on SE(3) (kernel property of FPE; bandwidth set per-coordinate from the perturbation envelope §8, so "similar pose" means "within envelope resolution").
- query(q): argmax over item memory of ⟨q, M_i⟩; one D×N GEMV.
- **Capacity contract (analytic, not empirical):** bundling of k items in dimension D is reliably decodable while k ≲ D / (2 ln N); with D = 8192, N = 4096 ⇒ k ≈ 490. The Fact Ledger caps bundle sizes at k_max = 64 (16× margin). Exceeding k_max is a compile error, not a runtime surprise.

**Complexity.** All ops O(D); query O(D·N) GEMV.

**CUDA.** The natural fit of the whole design: elementwise ops over D lanes, one thread per 4 components (vectorized float4/uint4 loads); query via cuBLAS `gemv` fp32 (bipolar: XOR+popc intrinsics, D/32 words per vector). Everything in L2 cache resident (D×N fp32 = 128 MB at max — item memory therefore bit-packed bipolar for the discrete side: 4 MB; FHRR vectors only for transient encodings).

**Budget.** 60 µs worst case (query included) — L3 is on the RT path only for monitor symbol lookups; encoding happens at event rate, not tick rate.

**Failure modes.**
| Failure | Detection | Response |
|---|---|---|
| Similarity collision | top-2 query margin < δ | return AMBIGUOUS (never silent nearest); L5/L6 must handle explicitly |
| Bundle over capacity | k > k_max | compile-time error |
| Symbol table full | N = N_max | refuse new symbols; L8 report (episodic design makes this rare) |

---

### L4 — Invariant Extraction

**Role.** Turn the single demonstration into segments, per-segment geometric invariants, a reference frame per invariant, and a symmetry-group attribution per invariant.

**State.** Demonstration trace buffer (poses of all L2 frames + contact events + force profiles, full episode, preallocated 5 min at 1 kHz = bounded); segment table; invariant candidate table.

**Update.**
1. **Segmentation.** Cut points = union of: zero-crossings of end-effector speed below hysteresis band; contact-set changes (from L2 CUSUM events); force-direction discontinuities (> 30° in contact frame within 50 ms). Segments shorter than 100 ms are merged forward. (All thresholds in the manifest; P2 makes these well-defined.)
2. **Candidate frames per segment.** {world, embodiment base, each proto-object frame, each contact frame active in the segment}.
3. **Frame selection — the single-demo problem, stated honestly.** With multiple demos one selects the frame minimizing cross-demo variance (task-parameterized methods). With ONE demo that criterion does not exist. USK uses within-segment evidence instead, in this deterministic preference order, and *records the ambiguity*:
   a. If a pose/force stays **constant** in candidate frame F during the segment (variance below noise floor) but varies in others ⇒ F is the constraint frame for that quantity.
   b. Contact frames outrank object frames outrank base outrank world (prior: manipulation constraints are contact/object-relative — this IS a prior, listed as P10-adjacent in the manifest).
   c. If two frames tie within resolution, the invariant is asserted in **both**, each with scope condition "frame-ambiguous, sibling=«id»"; the first execution that separates them (contradiction fires on the wrong one) narrows scope via L5 policy. One demo cannot do better; pretending otherwise would be a hallucinated capability.
4. **Invariants computed per segment** (Eqs. 5.13–5.16): terminal relative pose ΔX ∈ SE(3) in the selected frame; motion screw axis (θ̂, direction + pitch); arc-length-normalized curvature/torsion profile κ(s), τ(s) (time-reparameterization invariant by construction); contact-frame force direction and normal-force band; grasp/approach half-space.
5. **Symmetry attribution.** Each invariant is stamped with the group it is quotiented over, per this fixed catalogue (P10): frame-relative pose ⇒ invariant under global SE(3); κ(s), τ(s) ⇒ invariant under SE(3) × time-reparameterization; screw pitch ⇒ SE(3) × scale is **NOT** included unless the demo shows scale evidence — scale invariance is asserted only for invariants that are dimensionless (κ·L normalization requires an object length scale; if the object frame provides one, scale-quotient is attributed, else not). The failure mode when attribution is wrong is C7's detection path: the compiled monitor (L6) carries the group tag, and a violation pattern consistent with "constraint satisfied in a group-shifted frame" triggers the mismatch report instead of a plain failure.

**Complexity.** O(T) over the demo length, once, off the RT path; runs during the ≤ 2 s compile window (C3 budget: segmentation + invariants ≤ 500 ms of it, see §9.3).

**CUDA.** Embarrassingly parallel over (segment × candidate frame): one block per pair computes relative trajectories, variance, and invariants; curvature/torsion via Savitzky–Golay differentiation kernels (fixed coefficients, deterministic reduction).

**Budget.** Non-RT: ≤ 500 ms end of demo. Zero on the tick path.

**Failure modes.**
| Failure | Detection | Response |
|---|---|---|
| Over-segmentation (noisy demo) | > 32 segments | re-run with 2× hysteresis; if still, refuse compile with report "demonstration too noisy," ask for one re-demo (allowed: still single-demo per acquisition) |
| No frame yields constancy | all variances above floor | assert in preferred-order frame with LOW confidence + wide tolerance; flagged aspirational-transfer in ledger |
| Invariant underdetermined (e.g., force band from 1 contact event) | sample count below floor | wide band + scope condition "identified from k samples" |

---

### L5 — Fact Ledger

**Role.** Append-only store of symbolic-geometric assertions; contradiction detection; deterministic resolution; provenance and replay.

**State.** Append-only log (host memory + disk WAL); VSA index (L3 hypervector per fact for associative retrieval); scope-condition interval tree for O(log n) applicability queries.

**Fact schema** (exactly as mandated):
```
Fact {
  fact_id        : u64            // monotone, never reused
  predicate      : SymbolId       // e.g. REL_POSE_AT_END, FORCE_DIR, JOINT_TYPE
  geom_arg       : GeomValue      // SE(3) pose | screw | profile ref | scalar band (fp64)
  ref_frame      : FrameId        // from L2/L4 selection
  scope          : ScopeExpr      // conjunctive interval/set conditions over ledger-visible quantities
  provenance     : EpisodeId + SegmentId + demo-sample range
  confidence     : fp32           // at assertion time; NEVER updated in place
  supersedes     : Option<fact_id> // append-only revision chain
  symmetry_group : GroupTag       // from L4 attribution
}
```

**Update.**
- **Append** only. A revision appends a new fact with `supersedes` set and a *strictly narrower* scope on the old one's applicability (the old fact is not deleted; it stops matching outside its narrowed scope). Auditability: the full chain replays.
- **Contradiction detector.** At tick rate, only facts whose scope matches the current situation are *armed* (interval tree query at situation-change events, not per tick). An armed fact is violated when the live L2/L7 observation falls outside its geometric band by more than its stated tolerance for longer than its stated persistence time. Implemented as the same robustness monitors as L6 (shared code).
- **Resolution policy (deterministic, in order):**
  1. If the violated fact has a frame-ambiguous sibling (L4.3c) and the sibling is satisfied ⇒ append scope-narrowing on the violated one ("¬ this frame"), continue execution under sibling. No operator involvement.
  2. Else if violation is consistent with a plant-parameter change within envelope (L1 confidence recently dropped on relevant params) ⇒ append a variant fact with scope "post-episode-⟨id⟩ parameters," fork task program (L6 recompiles), continue if the recompile's preconditions hold.
  3. Else ⇒ **escalate**: safe halt (L8), emit the violated fact, the observation, and the two rejected resolutions with reasons. The operator decides.
  The policy is a pure function of (fact, observation, ledger, L1 confidence) — same inputs, same outcome, always.
- **Replay.** Every actuator command batch is stamped with the set of armed fact_ids whose monitors were in the L7 active constraint set (§L8). `replay(cmd_stamp)` reproduces the decision from the WAL bit-exactly (determinism contract §7.6).

**Complexity.** Arming: O(log n) at events. Monitoring: shared with L6, O(#armed) per tick, #armed ≤ 64 by the L3 capacity cap.

**CUDA.** Monitors on-GPU with L6; ledger itself host-side (append-only WAL, not latency-critical); VSA index queries via L3.

**Budget.** 20 µs tick share (arming amortized).

**Failure modes.** Contradiction storm (> 3 distinct facts violated in 1 s) ⇒ bypass policy steps 1–2, escalate immediately (the situation is outside anything one demo licensed). WAL write failure ⇒ execution continues to safe halt at segment boundary; no new facts asserted while unpersisted.

---

### L6 — Task Compiler

**Role.** Compile the armed fact set for a task into an executable STL program with runtime monitors and explicit preconditions.

**State.** Compiled program: DAG of segments; per segment an STL formula over L2/L7 signals; robustness-monitor state (one fp32 robustness value + staleness per clause); precondition table.

**Update.**
- **Compilation** (once per task/refork, ≤ 200 ms of the 2 s budget): each L4 segment i becomes
  φ_i = ◇_{[0,T_i]} ( ‖Log(X_F(t)⁻¹ · X*_i)‖_W < ε_i )  ∧  □ (safety clauses)  ∧  (contact clauses as until-formulas),
  with W, ε_i taken from the fact tolerances (Eq. 5.17 robustness semantics). Sequencing: φ = φ_1 ; φ_2 ; … with segment-transition events defined by the same detectors L4 used (so demo and execution segment identically).
- **Preconditions** — the compile *refuses* (with the named missing item) when: a required frame comes from an `UNIDENTIFIED` channel; an invariant's confidence is below floor AND its tolerance band exceeds the workspace scale; the actuator group's Jacobian confidence γ < γ_min; a required symmetry (e.g., new object frame exists) is absent in the current scene. This is where "cannot recognize a kettle without perception" surfaces as an explicit refusal (§10.5) rather than a wrong attempt.
- **Monitors.** Quantitative robustness ρ(φ, t) computed incrementally per tick (Eq. 5.17); ρ < 0 ⇒ violation event to L5/L8; ρ trending to 0 with velocity bound insufficient ⇒ *predictive* warning to L7 (feeds the C6 counterfactual interface: the same monitors evaluated on perturbed virtual signals answer "which perturbations break the task" before execution, §9.6).

**Complexity.** Compile O(#facts log #facts); monitors O(#clauses) per tick, #clauses ≤ 64.

**CUDA.** Monitors: one warp per clause, robustness as min/max reductions over W-weighted Log-coordinates — fused into the L7 kernel graph.

**Budget.** 40 µs tick share; compile off-path within the 2 s window.

**Failure modes.** Precondition refusal (by design, legible); monitor staleness (input Σ inflated by L2) ⇒ monitors evaluate on the confidence-inflated bound, i.e., they *hold* rather than guess.

---

### L7 — Constraint-Satisfying Execution

**Role.** Produce actuator commands satisfying the compiled constraints, under declared stability guarantees, with adaptation to plant drift. **Not a learned policy — a solver.**

**State.**
- QP data (H, g, A, lb, ub) preallocated at max size (n_a ≤ 12 per P12, #constraints ≤ 64).
- Adaptive-control state: reference model x_m; adaptation estimates θ̂_ad with projection bounds Θ (from §8 envelope); low-pass filter C(s) state (L1-adaptive structure).
- Sliding-mode boundary-layer state for contact phases.
- Warm-start vector (previous QP solution).

**Update (per 1 kHz tick).**
1. **Task-space reference** from the active STL clause: steepest-robustness-ascent direction on the constraint manifold — v* = argmax over the tangent cone of dρ/dt (closed form for the pose clauses: W-weighted geodesic direction Log(X⁻¹X*), Eq. 5.18).
2. **QP** (Eq. 5.19): min_q̇ ‖Ĵ q̇ − v*‖² + μ‖q̇‖² s.t. joint/velocity/torque limits, CBF safety constraints h(x) (workspace box, force ceiling: ḣ ≥ −αh), contact-cone constraints when in contact. Solver: dense active-set with warm start (fixed iteration cap 20; typically 1–3 active-set changes with warm start; hitting the cap ⇒ use last feasible iterate + L8 event — *bounded time beats optimality* on the RT path).
3. **Adaptive inner loop** (Eq. 5.20, L1-adaptive structure): fast estimation of matched uncertainty via piecewise-constant adaptation at tick rate; control signal filtered by C(s) so the adaptation rate is decoupled from robustness margins. Guarantee inherited from the classical result: uniformly bounded tracking error, bound proportional to plant drift within ρ_max (P5) and to the filter bandwidth — the *proof is the classical one*; USK's contribution is only wiring its assumptions to measured quantities (Ĵ confidence from L1, drift bound from §8). No new stability theorem is claimed.
4. **Contact phases:** sliding-mode force regulation along the contact normal with boundary layer (chattering bound = layer width), passivity-preserving (P6) blending between free-space and contact laws over 20 ms.

**Complexity.** QP: O(n³) per active-set iteration at n ≤ 12 ⇒ trivial; all fixed-size.

**CUDA.** The entire tick pipeline L2-propagate → monitors → reference → QP → adaptation is **one CUDA Graph** (§7.3). QP as a single-block persistent kernel (n ≤ 12 fits in shared memory entirely; cuSOLVER not used here — fixed-size Cholesky unrolled in registers, fp64 for the KKT factorization).

**Budget.** 250 µs worst case (20 active-set iterations).

**Failure modes.**
| Failure | Detection | Response |
|---|---|---|
| QP infeasible | active-set flag | project to closest feasible (velocity damping to zero along violated constraint); persistent ⇒ safe halt with the infeasible constraint named |
| Adaptation at projection boundary | θ̂_ad on ∂Θ for > 500 ms | plant outside declared envelope ⇒ L8 out-of-envelope halt |
| Jacobian confidence collapse mid-task | γ < γ_min | freeze motion, hand control to L1 for 2 s of micro-babbling re-identification in place (within safety envelope), resume if γ recovers, else halt |
| Sliding-mode chattering | high-frequency content in cmd | widen boundary layer one step; log precision loss to monitors |

---

### L8 — Introspection and Safety

**Role.** Anomaly detection, out-of-envelope halting, justification emission, replay/audit.

**State.** Anomaly aggregator (event queue from all layers); envelope table (§8) as live-checked bounds; justification stamp buffer (per command batch: armed facts, active constraints, monitor robustness values); flight-recorder ring (last 30 s of all layer states, preallocated).

**Update.**
- **Anomaly sources** (exhaustive): L0 dropout/clamp events; L1 NIS breach / confidence collapse; L2 filter inconsistency; L5 contradictions; L6 robustness violations; L7 infeasibility/projection-boundary. Each carries a severity from a fixed table; severities ≥ HALT trigger the safe-halt state machine.
- **Safe halt** = (i) command zero velocity through the QP with all task constraints dropped, safety constraints kept; (ii) if the gravity regressor ĝ has confidence ≥ floor, hold with gravity compensation, else engage brakes/zero-torque per the actuator typing; (iii) emit halt report: triggering events, armed facts, last 5 s robustness traces. Halting **never extrapolates**: no "recovery behaviors" exist that were not compiled from facts.
- **Justification emission** (C5/C6): API `why(cmd_batch_id) → {fact_ids, constraint_ids, robustness_values}`; human-readable rendering is a thin host-side formatter over the same stamps. Every action maps to named constraints — there is no other pathway by which actions are produced, so the property holds by construction, not by post-hoc explanation.
- **Replay/audit:** deterministic re-execution from the flight recorder + WAL (§7.6).

**Budget.** 30 µs tick share (stamping + envelope checks); reporting off-path.

**Failure modes.** The recorder itself failing ⇒ execution degrades to segment-boundary halting (no un-audited motion between segments). Watchdog: a host-side heartbeat independent of the GPU asserts hardware E-stop if the tick overruns 3 periods (GPU hang ⇒ physical safety never depends on the GPU, cf. L0).

**Tick budget roll-up (1 kHz path):** L0 120 + L1 150 + L2 180 + L3 60 + L5 20 + L6 40 + L7 250 + L8 30 = **850 µs ≤ 1000 µs period**, leaving 150 µs headroom for jitter; end-to-end p99 analysis in §7.7.

---

## 5. Mathematical Formulation

Classical results are stated with attribution class ("classical: …") and used, not re-derived. Non-classical compositions are derived. Zero unattributed equations (C1 acceptance test).

### 5.1 Lie-group machinery (classical: Murray–Li–Sastry; Brockett product-of-exponentials)

Pose X = (R, p) ∈ SE(3); twist ξ = (ω, v) ∈ se(3) ≅ ℝ⁶.

(1) Exp: se(3) → SE(3): Exp(ξ) = [ e^{ω̂} , Aω v ; 0 , 1 ], A_ω = I + (1−cosθ)/θ² ω̂ + (θ−sinθ)/θ³ ω̂², θ = ‖ω‖.
(2) Log = Exp⁻¹ with the standard series/closed form; near θ = 0 and θ = π use the Taylor/branch handling of §7.5 (fp64).
(3) Adjoint: Ad_X = [ R , 0 ; p̂R , R ].

### 5.2–5.5 Right-Invariant EKF on SE(3) (classical: Barrau–Bonnabel invariant filtering)

Error η = X̂ X⁻¹ (right-invariant), e = Log(η):

(4) Propagation: X̂⁺ = X̂ · Exp(ξ̂ Δt), Σ⁺ = F Σ Fᵀ + Q_d, with F = Ad_{Exp(ξ̂Δt)}⁻¹ (state-independent — the property motivating the choice).
(5) Correction for a body-frame observation z = h(X) + n: K = ΣHᵀ(HΣHᵀ+N)⁻¹, X̂ ← Exp(K(z − h(X̂))) · X̂, Σ ← (I−KH)Σ.

### 5.6 Recursive least squares with forgetting (classical: Ljung, system identification)

Model y_t = φ_tᵀθ + n:

(6) K_t = P_{t−1}φ_t (λ + φ_tᵀP_{t−1}φ_t)⁻¹; θ_t = θ_{t−1} + K_t(y_t − φ_tᵀθ_{t−1}); P_t = λ⁻¹(I − K_tφ_tᵀ)P_{t−1}.
Confidence γ = 1/tr(P). NIS gate: (y−φᵀθ)²/(φᵀPφ+σ²) compared to χ²₁ bands.

### 5.7–5.8 Sensorimotor dimensionality (classical: Philipona–O'Regan–Nadal; here: engineering formulation)

With delay-compensated stacked signals s ∈ ℝ^{n_s}, a ∈ ℝ^{n_a}:

(7) d̂ = rank_ε( C_sa ), C_sa = E[ (s−s̄)(a−ā)ᵀ ], ε from the P9 noise floor via the Marchenko–Pastur edge of the sample covariance (classical RMT threshold).
(8) Coherence at excitation frequency f: γ²_ca(f) = |S_ca(f)|² / (S_cc S_aa), tested against the χ² null at the declared false-alarm rate. **Composition note (new in placement, not in math):** frequency-tagged attribution — each actuator owning a private coprime frequency set so that (8) attributes coupling per-actuator concurrently — is standard multisine identification practice relocated into an autonomous typing layer.

### 5.9 Generalized-momentum disturbance observer (classical: De Luca–Mattone)

(9) r̂_t = K_O [ p(t) − ∫₀ᵗ (τ_cmd + Cᵀq̇ − ĝ + r̂) ], p = M(q)q̇; ‖r̂‖ estimates external interaction force/torque without force sensors; with force/tactile channels present, fused as an L2 observation.

### 5.10 Screw-axis regression for articulation (classical: screw theory; least-squares axis fitting)

(10) Given relative motions {ΔX_k} of a cluster pair, fit ξ_axis = argmin Σ_k ‖Log(ΔX_k) − θ_k ξ‖² over unit screws ξ; revolute iff pitch ≈ 0, prismatic iff ω ≈ 0; residual is the articulation-model test statistic.

### 5.11 CUSUM change detection (classical: Page)

(11) g_t = max(0, g_{t−1} + (‖r̂_t‖ − μ₀ − δ/2)/σ); alarm at g_t > h; (μ₀, σ) from the running free-space residual; (δ, h) fixed by the declared false-alarm/detection-delay trade in the manifest.

### 5.12 Fractional Power Encoding of SE(3) coordinates (classical basis: Plate's HRR / FHRR, Komer–Eliasmith FPE; **composition new here**)

Base phasor vector b_j ∈ ℂ^D, |b_j,i| = 1, for each Log-coordinate j ∈ 1..6. Encode pose X with coordinates c = Log(X) ∈ ℝ⁶:

(12) v(X) = ⊛_j b_j^{∘ c_j/σ_j}   (elementwise power = phase scaling; ⊛ = elementwise product),
giving ⟨v(X), v(X′)⟩ ≈ Π_j K_j((c_j−c′_j)/σ_j), a product of sinc-like kernels — i.e., **similarity decays with weighted geodesic distance on SE(3)**. *Derivation of the new part:* Log is a chart, not a group homomorphism, so (12) is chart-dependent; we fix the chart at the invariant's own reference frame (L4 selection), where the encoded quantities are exactly the frame-relative coordinates the task is defined in — the encoding is therefore equivariant with respect to precisely the group the invariant was quotiented over, and *deliberately not* globally SE(3)-equivariant (that would erase the very differences the monitor must detect). Bandwidths σ_j are set to **2× the §8 tolerance bands, not the bands themselves**: the kernel is sinc-shaped and vanishes exactly at one bandwidth, so σ_j = tol_j would make band-edge poses undecodable — with σ_j = 2·tol_j the band edge sits at sinc(½) ≈ 0.64. Falsifier: if two poses inside one tolerance band map to hypervectors with similarity below the decode threshold, the kernel claim is wrong (unit-tested; this falsifier caught exactly the σ_j = tol_j miscalibration in the v1.0 draft of this section).

### 5.13–5.16 Trajectory invariants (classical: differential geometry of curves; frame-relative invariants à la task-parameterized representations — used here without any mixture model)

For a segment trajectory p(s) arc-length parameterized in frame F:

(13) κ(s) = ‖p″(s)‖, (14) τ(s) = ⟨p′×p″, p‴⟩/‖p′×p″‖², — invariant under SE(3) of F and under time reparameterization by construction.
(15) Terminal invariant: ΔX = X_F(t_end)⁻¹ X_target(t_end).
(16) Contact force invariant: direction d̂_f = f̂/‖f̂‖ in contact frame; band [f_min, f_max] from the demo profile ± k·σ (k from manifest).

### 5.17 STL quantitative semantics (classical: Donzé–Maler robustness)

(17) ρ(μ_{g>0}, t) = g(x_t); ρ(φ∧ψ) = min(ρ_φ, ρ_ψ); ρ(◇_{[a,b]}φ, t) = max_{t′∈[t+a,t+b]} ρ(φ, t′); incremental sliding-window min/max (Lemire deque) for the RT monitors.

### 5.18 Robustness-ascent reference (composition: standard geodesic control shaped by (17))

(18) For the pose clause ‖Log(X⁻¹X*)‖_W < ε: v* = k_v · X · (W Log(X⁻¹X*)) / max(‖·‖_W, ε_num), saturated by the envelope velocity ceiling. This is geodesic proportional control; the composition (reference direction = steepest ascent of monitor robustness) makes controller and monitor share one definition of "progress," removing the classical mismatch between tracking error and specification satisfaction.

### 5.19 Execution QP (classical: task-space QP control with CBFs, Ames et al. for the CBF rows)

(19) min_{q̇} ½‖Ĵq̇ − v*‖² + ½μ‖q̇‖² s.t. q̇ ∈ [q̇_lo, q̇_hi]; ∇h(x)ᵀ(∂x/∂q)q̇ ≥ −αh(x) ∀ safety barriers h; F_cone rows in contact.

### 5.20 L1-adaptive inner loop (classical: Hovakimyan–Cao; stated, not re-proved)

(20) Piecewise-constant adaptation: σ̂_{k+1} = −Φ⁻¹(T_s) e^{Λ T_s} x̃_k; u = C(s)[−σ̂]; with the classical guarantee: for plant uncertainty inside the projection set Θ and drift rate ≤ ρ_max, tracking error uniformly bounded, bound shrinking with filter bandwidth subject to the robustness margin trade-off. USK asserts nothing beyond the hypotheses it can *check at runtime* (θ̂ interior to Θ, L1-layer drift estimate ≤ ρ_max); when the hypotheses fail, L8 halts — the guarantee is enforced by supervision, not assumed.

---

## 6. Novelty Ledger

Honest headline, per C1's operational definition: **USK contains no new mathematics at the primitive level, and this document claims none.** The brief's claim "based on original mathematics written from scratch" is reframed: originality is claimed *only* at the level of composition and formulation, as the columns below delimit. Every equation in §5 is attributed. (The original claim as stated is marked unsatisfiable in §10.1.)

| Component | Prior art it draws on | What is genuinely new here | What would falsify the novelty claim |
|---|---|---|---|
| Frequency-tagged autonomous embodiment typing (L1) | Multisine system ID; Philipona/O'Regan sensorimotor contingencies | Fusing MSI frequency attribution with SMC dimensionality analysis into a zero-config hot-plug typing layer with a formal degradation contract | Prior system that autonomously types unlabeled mixed sensor/actuator sets with per-channel refusal semantics |
| Chart-fixed FPE of SE(3) invariants (L3/§5.12) | FHRR (Plate); FPE (Komer/Eliasmith); VSA surveys | Encoding frame-relative Log-coordinates in the invariant's own chart so hypervector similarity matches task-relevant geodesic distance and equivariance matches the quotient group exactly | Published VSA encoding of SE(3) with the same chart-equivariance argument |
| Single-demo frame selection with recorded ambiguity (L4) | Task-parameterized movement representations (multi-demo variance minimization) | Replacing the (unavailable) cross-demo variance criterion with within-segment constancy + preference prior + explicit ambiguity forking into the ledger | A method that provably resolves frame ambiguity from one demo without a preference prior (information-theoretically doubtful; see §10) |
| Append-only fact ledger with scope-narrowing revision (L5) | Truth-maintenance systems; event sourcing; STL monitoring | Marrying TMS-style scoped assertions to quantitative STL monitors with a deterministic 3-step resolution policy and bit-exact replay | Prior robotic memory with in-place-immutable facts + scoped supersession + runtime geometric contradiction detection |
| Monitor-as-controller coupling (§5.18) | STL robustness (Donzé–Maler); geodesic control; funnel/robustness control literature | Sharing one robustness definition between the executive reference generator and the runtime monitor across the compiled task program | The same construction published as such (funnel control is adjacent; the compiled-STL-shared-semantics wiring is the claimed delta) |
| The stack as a whole | All of the above | An end-to-end sensorimotor system in which *every* capability is traceable to a manifest prior or to demo content, with refusal rather than degradation elsewhere | Any capability demonstrated by the system not traceable per the audit — this falsifies the architecture's core claim, not just novelty |

---

## 7. CUDA Engineering Plan

Target: single mid-range GPU (reference class: 8–12 GB, ~30–60 SMs), CUDA 12.x, C++20 host. No ML frameworks. Libraries: cuBLAS, cuSOLVER, Thrust/CUB, CUDA Graphs, NVTX. Eigen host-side only.

### 7.1 Process and stream architecture

- **RT stream (highest priority):** the 1 kHz tick graph (§7.3).
- **Copy stream (high):** L0 H2D/D2H, pinned staging.
- **Perception stream (medium):** vision-rate L2 clustering/corrections, double-buffered into the tick graph.
- **Analysis stream (low):** L1 SVD/MI, L4 extraction, L6 compile.
- Host RT thread pinned to an isolated core, `SCHED_FIFO` (Linux deploy; macOS dev builds run without RT scheduling and make no latency claims). Host watchdog independent of GPU (L8).

### 7.2 Kernel decomposition and sizing rationale (per layer)

| Layer | Kernels | Grid/block rationale |
|---|---|---|
| L0 | `k_resample_all` (1 fused) | one block/channel (≤128 threads over dims): channels independent, tiny — fusion amortizes launch |
| L1 | `k_goertzel_accum`, `k_rls_batched` (+ cuSOLVER potrf/potrsBatched for P updates) | Goertzel: thread per (channel,freq), one block; RLS: warp per sensor group — n_a ≤ 12 ⇒ P is ≤ 12×12, fits registers/shm per warp |
| L2 | `k_riekf_prop`, `k_riekf_corr`, `k_momentum_obs`, `k_cusum` | warp per tracked frame (15-state filter in registers via shuffles); ≤16 frames ⇒ 1 block total |
| L3 | `k_vsa_bind`, `k_vsa_bundle`, `k_fpe_encode`, cuBLAS `gemv` (query) | D=8192 fp32 ⇒ 2048 float4 lanes; 8 blocks × 256 threads; bipolar path uint4 + `__popc` |
| L6 | `k_stl_monitors` | warp per clause, ≤64 clauses ⇒ 2 blocks; Lemire deques in shared memory |
| L7 | `k_qp_persistent` | ONE block, 128 threads, persistent across active-set iterations: n≤12 KKT fits entirely in shm; inter-block sync would cost more than it buys |
| L8 | `k_stamp_and_check` | 1 block; envelope checks + stamp writes |

### 7.3 CUDA Graphs

The whole tick (L2-prop → monitors → reference → QP → adaptation → stamp → D2H of commands) is captured once as a CUDA Graph and launched per tick: one `cudaGraphLaunch` (~5 µs) instead of ~15 kernel launches (~150 µs of launch overhead — the difference is the feasibility margin of the 1 kHz loop). Perception corrections enter via a double-buffered parameter node (graph exec update of a device pointer, no re-capture). Re-capture happens only at task recompile (L6), off the RT path.

### 7.4 Batched small-matrix work

All per-joint/per-contact/per-frame linear algebra is ≤ 15×15. Policy: **register/shm-resident hand-rolled Cholesky for RT-path** (fixed size, fully unrolled, deterministic); cuSOLVER batched (`potrfBatched`, `gesvdjBatched`) only on the analysis stream where problem counts are large (L1 coherence batches, L4 per-segment fits) and latency is soft.

### 7.5 Numerical strategy

| Computation | Precision | Justification (conditioning) |
|---|---|---|
| SE(3) Exp/Log, on-manifold integration | **fp64** | Log near θ→0 and θ→π loses up to ~half the mantissa in the sinθ/θ terms; fp32 leaves ~11 effective bits — beneath the envelope resolution after 10³ compositions/s. Series switchover at θ < 10⁻⁴, dedicated θ≈π branch. |
| Covariance updates (RIEKF, RLS P) | **fp64** + Joseph-form / Cholesky-factor updates | Subtraction-form covariance updates are the classic fp32 indefiniteness factory; Joseph form + fp64 keeps Σ ≻ 0 within NIS-testable bounds |
| QP KKT factorization | **fp64** | Active-set pivoting on near-degenerate constraints (contact + limits simultaneously) is ill-conditioned exactly when it matters (contact transitions) |
| VSA ops, monitors, resampling, Goertzel | fp32 | Quasi-orthogonality margins are O(1/√D) ≫ fp32 eps; monitors compare against tolerances ≫ fp32 resolution |
| Force/residual observers | fp32 accumulate in fp64 | long integrals (Eq. 5.9) drift in fp32; state kept fp64, I/O fp32 |

### 7.6 Determinism contract (bit-reproducibility)

- Fixed reduction orders everywhere: no atomics-based FP accumulation; reductions via CUB block/warp reduce with fixed tree shape and fixed block counts (grid sizes are compile-time constants — possible because all problem sizes are capped by the manifest).
- cuBLAS calls restricted to routines with deterministic algorithms at fixed dimensions (gemv with fixed lda; no split-K); math mode pinned, TF32 disabled.
- RNG: Philox 4×32 counter-based, seeded from the episode seed; babbling schedules and VSA bases are pure functions of (seed, index).
- Single GPU, single context, fixed clock policy documented for test rigs (clocks don't change FP results but do change timing measurements).
- CI gate: replay of a 10-minute recorded trace must produce a bit-identical command log (this is the C1/C5 replay test in §9).

### 7.7 Worst-case timing analysis (budget, to be validated in Phase 1)

End-to-end p99 < 5 ms decomposes as: sensor transport + driver (outside USK, measured per rig, budget 2000 µs) + L0 ingest 120 + tick pipeline 850 (§4 roll-up, worst-case path incl. 20 QP iterations) + command D2H + bus 300 + actuator driver (rig, budget 1000) ⇒ 4270 µs. Methodology: worst-case, not average — every kernel is timed at its cap (max frames, max clauses, max active-set iterations) under concurrent perception-stream load, with `cudaEvent` timelines + NVTX ranges; the p99 gate in CI runs the full concurrent workload for 10⁶ ticks. Pinned memory everywhere on the RT path; zero `cudaMalloc`/`cudaFree` after init (pool allocator, checked by an interposer in CI); no implicit sync (no pageable transfers, no default-stream use, `cudaStreamNonBlocking` throughout).

### 7.8 Header-level API sketches

```cpp
// ---- usk/types.h ----------------------------------------------------
namespace usk {
using f32 = float; using f64 = double; using u32 = uint32_t; using u64 = uint64_t;

struct SE3    { f64 R[9]; f64 p[3]; };                  // column-major
struct Twist  { f64 w[3]; f64 v[3]; };
struct Cov15  { f64 L[15*15]; };                        // Cholesky factor, lower

enum class ChanKind : u32 { Unknown, SensorLinear, SensorNonlinear, Actuator, Unidentified };
struct ChannelDesc { u32 id; f32 rate_hz; u32 dim; f32 lo, hi;
                     bool bounded, discrete; ChanKind kind; f32 confidence; };

// ---- usk/l0_transport.h ---------------------------------------------
struct RingBuffer { f32* data; u64 cap; std::atomic<u64> w, r; };      // SPSC, preallocated
struct ClockModel { f64 alpha, beta; f64 P[4]; };                       // RLS state
class Transport {
public:
  int  attach(const void* transport_ep, ChannelDesc* out);              // hot-plug
  void detach(u32 chan_id);
  // fused device resample of all channels to the tick; called from graph capture
  static __global__ void k_resample_all(const RingView* rings, ClockModel* clocks,
                                        f32* tick_frame /*[sum dims]*/, f64 t_tick);
  bool clamp_and_send(const f32* cmds, u32 n);                          // HOST redundant safety
};

// ---- usk/l1_embodiment.h --------------------------------------------
struct RlsBlock  { f64 theta[12*12]; f64 Pchol[12*12]; f32 lambda, nis, conf; u32 rows, cols; };
struct Excite    { f32 freqs[8], amps[8], phases[8]; f32 e_budget, e_spent; };
class Embodiment {
public:
  void  begin_exploration(const SafetyEnvelope&, f32 t_budget_s, f32 e_budget);
  DimReport dimensionality() const;                    // d_hat, CI, per-channel attribution
  static __global__ void k_goertzel_accum(const f32* tick_frame, const ExciteBank*,
                                          f64* coherence_accum);
  static __global__ void k_rls_batched(RlsBlock* blocks, u32 n_blocks,
                                       const f32* ds, const f32* da);
  const RlsBlock& jacobian(u32 group) const;           // live, incl. during execution
};

// ---- usk/l2_geometry.h ----------------------------------------------
struct FrameState { SE3 X; Twist xi; Cov15 S; u32 cluster_id; f32 staleness; };
struct Contact    { u32 a, b; SE3 C; f64 f[3]; f32 conf; };
class Geometry {
public:
  static __global__ void k_riekf_prop(FrameState* fs, u32 n, f64 dt);
  static __global__ void k_riekf_corr(FrameState* fs, const Obs* obs, u32 n_obs);
  static __global__ void k_momentum_obs(const f32* q, const f32* qd, const f32* tau,
                                        const DynParams*, f64* r_hat);
  static __global__ void k_cusum(const f64* r_hat, CusumState*, ContactEvent* out);
  SE3  relative(u32 frame, u32 in_frame) const;        // lazy, host-visible mirror
};

// ---- usk/l3_vsa.h ---------------------------------------------------
struct HV   { f32* phase; };                            // FHRR, D phases
struct HVb  { u32* bits;  };                            // bipolar, D/32 words
class Vsa {
public:
  static constexpr u32 D = 8192;
  static __global__ void k_bind   (const f32* a, const f32* b, f32* out);       // phase add
  static __global__ void k_bundle (const f32* const* xs, u32 k, f32* out);
  static __global__ void k_fpe_encode(const f64 c[6], const f32* bases /*6×D*/,
                                      const f32 sigma[6], f32* out);            // Eq. 5.12
  QueryResult query(const HV& q) const;                 // GEMV vs item memory; AMBIGUOUS if margin<δ
  SymbolId    intern(const char* name);                 // deterministic from (seed,name)
};

// ---- usk/l5_ledger.h ------------------------------------------------
struct ScopeExpr { /* conjunction of interval/set predicates over ledger-visible signals */ };
struct Fact { u64 id; SymbolId pred; GeomValue g; u32 frame; ScopeExpr scope;
              Provenance prov; f32 conf; u64 supersedes; GroupTag sym; };
class Ledger {                                          // host-side, WAL-backed
public:
  u64  append(const Fact&);                             // the ONLY mutation
  void arm_for_situation(const Situation&, ArmedSet* out);           // interval tree
  Resolution resolve(const Violation&) const;           // deterministic 3-step policy
  ReplayResult replay(u64 cmd_stamp) const;             // bit-exact
};

// ---- usk/l6_compiler.h ----------------------------------------------
struct StlClause { u32 kind; u32 signal; f32 W[6]; f32 eps; f32 t0, t1; u64 fact_id; };
struct TaskProgram { StlClause clauses[64]; u32 n; SegmentDag dag; Precond pre[16]; u32 n_pre; };
class Compiler {
public:
  CompileResult compile(const ArmedSet&, const Geometry&, TaskProgram* out); // refuses w/ named gap
  static __global__ void k_stl_monitors(const TaskProgram*, const f32* signals,
                                        f32* rho /*[n]*/, MonitorState*);
};

// ---- usk/l7_exec.h --------------------------------------------------
struct QpData { f64 H[12*12]; f64 g[12]; f64 A[64*12]; f64 lb[64], ub[64]; u32 n, m; };
class Executive {
public:
  static __global__ void k_reference(const TaskProgram*, const FrameState*, f32 v_star[6]);
  static __global__ void k_qp_persistent(QpData*, f64* qdot_out, QpStats*);   // 1 block, warm start
  static __global__ void k_l1_adapt(const f32* x, const f32* x_ref, AdaptState*, f32* u);
  void build_graph(cudaGraphExec_t* out);               // captures full tick pipeline
};

// ---- usk/l8_introspect.h --------------------------------------------
class Introspect {
public:
  void stamp(u64 tick, const ArmedSet&, const f32* rho, const f32* cmds);
  Why  why(u64 cmd_batch_id) const;                     // {fact_ids, constraints, rho}
  void safe_halt(HaltReason);                           // never extrapolates
  bool heartbeat_ok() const;                            // host watchdog, GPU-independent
};
} // namespace usk
```

---

## 8. Perturbation Envelope Table

"Completely robust" (C4) is replaced by this declared envelope. Inside: task completes with the L7 guarantee. At boundary: L8 warning, execution continues with tightened monitors. Outside: **safe halt with named cause** — never extrapolation. Values are the *design* envelope to be validated in Phase 3; they parameterize Θ (adaptation projection set), σ_j (VSA bandwidths), and monitor tolerances — one source of truth.

| Axis | Supported range | At boundary | Out of envelope |
|---|---|---|---|
| Object pose (task frame) | full SE(3) within reachable workspace ∩ safety box | reachability margin < 10% ⇒ warn | unreachable ⇒ compile-time refusal (precondition), not runtime failure |
| Object scale | ±25% of demo object, only for invariants tagged scale-quotient | tolerance bands widen proportionally | untagged invariant + scale change ⇒ contradiction fires (by design, C7 path) |
| Mass / inertia deviation | ±50% of identified value, drift ≤ ρ_max = 10%/s | adaptation active, tracking bound grows per Eq. 5.20 | θ̂ on ∂Θ > 500 ms ⇒ halt |
| Friction coefficient μ | [0.2, 1.2] on contact tasks | sliding-mode boundary layer widens; force band monitors loosen to demo-band × 1.5 | slip detected outside cone ⇒ halt (deformable/adhesive surfaces are OUTSIDE envelope, §10.4) |
| Link length / gear ratio | ±20%, changing no faster than ρ_max | live Ĵ re-identification (L1) absorbs; γ dip triggers micro-babbling pause | γ < γ_min after 2 s re-ID ⇒ halt |
| Sensor dropout | any 1 of the channels a frame depends on, if remaining rank ≥ required | Σ inflation; monitors hold on inflated bounds | frame unobservable ⇒ halt at segment boundary |
| Sensor latency jitter | ≤ ±5 ms about the identified delay | Farrow resampler + clock RLS absorb | clock RLS residual > 5σ sustained ⇒ channel excluded; if load-bearing ⇒ halt |
| Actuator saturation margin | commands ≤ 80% of declared envelope in nominal plan | QP rides the constraint (feasible by construction) | QP infeasible > 100 ms ⇒ halt with violated-constraint report |

---

## 9. Evaluation Protocol (C1–C7 as runnable procedures)

Each test is a repeatable procedure with a binary pass criterion and a defined fixture. No performance numbers are promised in advance; the procedures *produce* the numbers.

**9.1 [C1] Attribution audit.** Fixture: this document + code. Procedure: an external reviewer (robotics PhD, not an author) walks every equation in §5 and every formula in code comments, mapping each to (a) a cited classical result or (b) a §5-numbered derivation. Pass: zero unmapped equations. Plus the determinism replay: 10-min recorded trace → bit-identical command log twice on the same rig.

**9.2 [C2] Alien-embodiment test.** Fixture: sensor/actuator set excluded from all development rigs (e.g., tactile array + monocular camera + magnetometer; actuators with unknown gearing), attached via the transport layer only. Procedure: power on, declare the P14 safety envelope, start exploration with the budgeted (T_explore, E_max). Pass: d̂ equals the rig's ground-truth compensable DOF (known to the experimenters, not the system); a commanded 6-DOF (or d̂-DOF) end-effector displacement via the identified Ĵ achieves > 70% of commanded displacement direction cosine; zero code changes; zero config beyond P14. Also verify the degradation contract: the magnetometer (if uncoupled to actuation) must appear as `UNIDENTIFIED` with its evidence, and any use of it in a compile must be refused.

**9.3 [C3] One-shot acquisition, three task classes.** Fixtures: (a) pose-to-pose transfer (pick-place between fiducial-marked poses), (b) contact-rich insertion (peg-in-hole, clearance declared), (c) articulated manipulation (door/drawer with handle). Procedure: one kinesthetic demo each; measure t_compile = end-of-demo → first actuator command of autonomous attempt, and success per task-specific check (final pose within tolerance / insertion depth / articulation angle). Pass: t_compile < 2 s (budget: L4 ≤ 500 ms + L6 ≤ 200 ms + margin); ≥ 1 success per class within 3 attempts without re-demonstration. **Note:** embodiment identification (9.2) runs ONCE per embodiment, before demos; it is excluded from t_compile and this is stated openly (§10.6) — "zero prior training" means zero *task*-prior data, not zero self-knowledge.

**9.4 [C4] Mid-execution perturbation gauntlet.** Fixture: task 9.3(b) mid-execution. Procedure, scripted: at 25% progress swap a link extension (+20% length); at 50% add +30% payload; at 60% rotate the target fixture 45°; at 75% kill one sensor channel. Pass: task completes OR halts safely with the correct named cause; zero retraining/restart/recompilation (recompile-by-fork via L5 policy-2 counts as allowed — it is the designed path — but a cold restart does not); every response traceable in the flight recorder.

**9.5 [C5] Fact audit + contradiction firing.** Procedure: (i) for 100 random command batches from 9.3 runs, call `why()`; verify each maps to armed facts and monitors, and `replay()` reproduces the command bit-exactly. (ii) Physically violate a stored fact within its scope (e.g., glue the drawer shut). Pass: contradiction event fires before any monitor-silent degradation (defined as: no 500 ms window in which tracking error grows > 2× with no ledger event); resolution follows the deterministic policy; the escalation report names the violated fact.

**9.6 [C6] Measured proxies for "cognition" — with a declared limitation.** (a) *Compositionality:* demos of "grasp X" and "place at Y" as separate tasks; command the composition; pass = execution with zero additional demos (mechanism: L6 DAG concatenation with precondition chaining). (b) *Counterfactual competence:* before executing the pour task, present 5 scripted perturbations (e.g., "target rotated 90°," "vessel mass doubled," "vessel replaced by one 3× wider"); the system evaluates each by running its compiled monitors on virtually perturbed signals (§L6) and predicts complete/violate; pass = 5/5 correct against subsequent physical trials. (c) *Abstraction across geometry (pour: cup → kettle → offset-handle jug → 30° incline):* **pass is defined ONLY under fiducial/feature-instrumented vessels** such that L2 can construct the vessel frame and rim geometry without semantic perception. Without instrumentation this test is UNRUNNABLE by this design, and §10.5 says so — an uninstrumented pass would be evidence of a smuggled prior, i.e., a *failure* of the C1 audit. (d) *Justification:* every action in (a)–(c) passes the 9.5(i) audit. The words "genuine cognition," "understanding," and any consciousness adjacency appear nowhere in system claims.

**9.7 [C7] Symmetry-mismatch detection.** Fixture: a task deliberately non-invariant under an attributed group — e.g., demo a placement the system tags SE(3)-quotiented, on a rig where the true task is gravity-aligned (pouring: the vertical is task-relevant; a naive SE(3)-quotient over the full pose group is wrong under table incline). Procedure: execute under the group-shifted condition. Pass: the system reports "monitor violation pattern consistent with symmetry mismatch on invariant ⟨id⟩, group ⟨tag⟩" (the L6 group-tag diagnostic) rather than a bare failure; the ledger records a scope-narrowed revision. (Design consequence already taken: gravity direction, when identifiable from L1/L2 dynamics, is always offered as a candidate frame axis so the pour demo quotients over SE(2)×translation, not SE(3) — the test verifies the *detection path* on a case where attribution is deliberately forced wrong.)

---

## 10. Impossibility and Risk Register

Written to the mandated tone: after reading this, a skeptical reviewer should believe we know exactly where USK breaks.

**10.1 "Foundation model" is a category error — and C1's "original mathematics" is unsatisfiable as stated.** No pretraining ⇒ no foundation-model capability class: no open-vocabulary perception, no language grounding, no cross-task statistical transfer. Separately: essentially all load-bearing mathematics here (Lie groups, invariant filtering, RLS, VSA algebra, STL, adaptive control) is classical; a system built on "original mathematics from scratch" would either secretly reinvent these or be wrong. We satisfy C1's *operational* definition (no backprop-trained substrate, full attribution) and reject its literal phrasing.

**10.2 No free lunch, stated as a design fact.** One-shot acquisition works *because* P1–P14 are strong. Every prior is a bet against some class of worlds: USK will fail — detectably, but fail — on deformables and fluids (P1), slow-thermal or stochastic-delay plants (P3), adversarially active environments (P6), adhesive or soft contact (P7), and tasks whose success criterion is not expressible as frame-relative geometric/force constraints (almost everything semantic: "make it look nice," "hand it to the person politely"). The manifest is exactly the list of ways to break the system, published on purpose.

**10.3 Immutable facts vs. robustness — the real tension and the honest residue.** Naive immutability is brittle (a fact wrong once is wrong forever); naive mutability destroys auditability (C5). Scope-narrowing supersession resolves the *mechanics*: old facts stop applying without being falsified retroactively, and every decision replays. The residue it does NOT resolve: (i) scope conditions are drawn from ledger-visible quantities only — a contradiction caused by something no sensor measures gets attributed to the nearest measurable scope, which can be wrong in a way that only more contradictions reveal; (ii) policy step 2 (parameter-change fork) can mask a genuine task change as a plant change for one episode. Mitigation is the contradiction-storm escalation, not a proof.

**10.4 Contact-rich manipulation under unmodeled friction and deformables is provably underdetermined from one demo.** A single trajectory through a contact task samples one path through a (μ, geometry, compliance) parameter family; infinitely many parameter combinations reproduce the same observed wrench profile (the identification problem is underdetermined: unknowns exceed the rank of the excitation one demo provides). USK's response is honest scoping, not a solution: force invariants carry wide bands and "identified from k samples" scope conditions; execution leans on feedback (sliding mode) rather than accurate models; deformables are outside the envelope entirely. Insertion tolerance below the force-feedback resolution of the rig is not achievable by this design and no test in §9 claims it.

**10.5 Perceptual grounding without pretrained perception — what USK genuinely cannot recognize.** USK's percepts are: rigidly co-moving feature clusters, contact events, forces, identified kinematic couplings. It has **no** category recognition (cup vs. kettle), no material recognition, no affordance recognition beyond "geometry compatible with the demonstrated invariant," no occlusion completion. Consequences, plainly: C6's cup→kettle transfer, as written in the brief, is **aspirational** — it requires vessel geometry (rim, axis) that only instrumentation (fiducials, depth-derived features) can supply without pretrained vision. USK's contract is to *refuse at compile time* with the named missing percept, which is the strongest honest behavior available. Anyone reading a demo video of USK "pouring from a novel kettle" should ask to see the markers.

**10.6 Residual aspirational claims from the original brief, stated plainly.**
- "Connects to *any* arbitrary sensors/actuators" → any within P3/P4/P12 identifiability and the exploration budget; a bare RGB stream is typed but yields no object frames (10.5).
- "Zero prior training and zero prior data" → true for task data; the per-embodiment babbling episode is data collected *by* the system *before* the task and we count it openly (9.3 note). "Zero" as literally stated is false for any system that must know its own body.
- "Completely robust" → replaced by §8; the word "completely" does not survive contact with physics.
- "Genuine cognition / understanding" → replaced by three measurable properties (9.6); the metaphysical claim is neither made nor testable.
- "2 seconds to first execution" → achievable for compile (budgeted 700 ms + margin); NOT inclusive of embodiment ID, and stated so.
- 5 ms p99 end-to-end → the on-GPU budget closes at 850 µs/tick with headroom (§7.7); the end-to-end figure depends on rig transport (budgeted, unvalidated until Phase 1). If a rig's sensor stack alone exceeds 3 ms, the target is unmeetable on that rig and USK will report, not hide, it.

**10.7 Engineering risks (top 5, with kill criteria wired to §11).** (1) QP active-set worst case exceeding budget on contact transitions → mitigation: iteration cap + last-feasible fallback; kill criterion wk 6. (2) RIEKF consistency under crude feature front ends → NIS gate + envelope; kill wk 8. (3) Frequency-tagged typing failing on strongly nonlinear plants → MI fallback path; kill wk 4. (4) Determinism vs. third-party library updates → pinned versions + CI bit-replay gate from wk 2. (5) Single-demo frame ambiguity resolving slowly in practice (many forks) → measured fork-rate metric; if > 2 forks/task median by wk 10, the preference prior gets a revision pass (that is a *research* risk, flagged as such).

---

## 11. 90-Day Implementation Roadmap (4 engineers: E1 RT/CUDA, E2 estimation/geometry, E3 symbolic/ledger/compiler, E4 control/integration/rig)

Weekly milestones; each week lists its **kill criterion** (unmet ⇒ scope cut per the listed fallback, decided that Friday — no silent slips).

| Wk | Milestone (owner) | Kill criterion → fallback |
|---|---|---|
| 1 | Repo, CI, determinism harness (Philox, pinned libs, bit-replay gate) (E1); rig bring-up + P14 envelope declaration (E4) | CI bit-replay green on hello-kernel → non-negotiable, blocks all |
| 2 | L0 transport + typing on live rig; host-side redundant clamp (E1,E4); SE(3) fp64 device lib w/ branch tests (E2) | Log/Exp round-trip error < 1e−12 incl. θ≈π → else fp64 policy rework |
| 3 | L1 Goertzel coherence + RLS batched; babbling under envelope on rig (E2,E4) | per-actuator attribution correct on rig w/ known DOF → else MI-only path (slower budget) |
| 4 | L1 dimensionality (SVD+MP threshold) + degradation contract; alien-channel dry run (E2) | d̂ correct on 2 rig configs → RISK 3 kill: descope nonlinear-only channels to v2 |
| 5 | L2 RIEKF + momentum observer + CUSUM contact on rig (E2); L3 VSA lib + FPE + capacity unit tests (E3) | NIS in-band 95% over 10 min; FPE kernel property test green → else D→16384 / bandwidth retune |
| 6 | L7 QP persistent kernel + CUDA Graph of full tick; timing rig (E1,E4) | tick p99 ≤ 850 µs at caps → RISK 1 kill: cap active-set to 10, accept looser tracking |
| 7 | L4 segmentation + invariants on recorded demos; frame-selection w/ ambiguity forks (E3,E2) | 9.3(a) demo segments match hand labels ≥ 90% → else threshold pass + one re-demo allowance |
| 8 | L5 ledger (WAL, arming, policy) + L6 compile of pose tasks; **first end-to-end one-shot pick-place** (all) | t_compile < 2 s AND 1 autonomous success → gate for Phase 3; RISK 2 kill: fiducial-only perception for v1 |
| 9 | L8 introspection: why(), replay, safe-halt; watchdog E-stop test (E1,E4) | replay bit-exact on live episode → non-negotiable (C5) |
| 10 | Contact tasks: insertion compile + sliding-mode phase; 9.3(b) attempts (E4,E2) | 1 success/3 attempts → descope clearance (declare wider envelope), publish honestly |
| 11 | C4 gauntlet scripting + adaptation envelope Θ wiring; 9.4 runs (E4) | halts are safe + causes named 100% → else HALT-severity table rework before any demo |
| 12 | Articulation (screw fit) + 9.3(c); C7 mismatch detection test 9.7 (E2,E3) | mismatch *reported* (not bare-failed) → else group-tag diagnostic redesign |
| 13 | Full §9 protocol run, external C1 audit scheduled; envelope table §8 validated/amended; v1.0 report with measured numbers replacing all budgets (all) | Any §9 test unrunnable → it ships marked UNRUNNABLE with cause, per §10 — never quietly dropped |

---

*End of specification. Every budget herein is a target until Phase-1 measurement; every capability is traceable to §3 or to demo content; everything else is listed in §10.*
