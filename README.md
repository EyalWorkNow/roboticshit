# USK — one-shot sensorimotor task acquisition

A C++20, header-only reference implementation of a sensorimotor engine that
acquires manipulation and locomotion behaviors **without pretraining**: it
identifies its own body and the ambient physics online, compiles tasks from a
**single demonstration**, remembers what it learned per object and per terrain
region, schedules its own practice when uncertain, and **halts honestly with a
named reason** instead of acting outside its declared validity envelope.

Every claimed behavior has a falsifying test; everything replays bit-exactly
(counter-based RNG). 16 gate suites run in CI. Proprietary — all rights reserved.

## Try the simulators (no build needed)

Everything in `demo/` is a self-contained HTML page — an in-browser port of the
C++ reference (illustrative; the C++ suites are the audited numbers).

```sh
python3 demo/serve.py        # then open http://localhost:8600/usk_lab.html
```

or just open `demo/usk_lab.html` directly in any modern browser.

| Page | What it shows |
|---|---|
| `usk_lab.html` | **Start here.** Both worlds in one page with a switcher |
| `usk_arena3d.html` | 3-D articulated arm: online identification, skill memory, multi-carry, 2/4-finger grasp, physics presets (EARTH/MOON/STORM/ICE), self-practice |
| `usk_walker.html` | Terrain walker: sculpt hills/ice/water live, goal flags, friction/drag identified through its own feet, terrain memory, autonomous patrol |
| `usk_physics_gauntlet.html` | 2-D lab: adaptive physics gauntlet + **teach-by-dragging** (drag one demo, it compiles and replays in a relocated scene) |

## NVIDIA PhysX press experiment

[Watch the film](exam/physx/film/USK-PhysX.mp4) · [Open the 3D replay](exam/physx/G1.usdz) · [Review methods and results](isaac/PHYSX.md)

A fixed G1 elbow probes a spring-loaded cap. Three demonstrations teach the
task memory to select a press command from one measured height. The RBF and
linear controllers both passed 12/12 simulated cases. The fixed command
passed 2/12. The run used standalone NVIDIA ovphysx on CPU.

![G1 simulated press](exam/physx/film/comparison.jpg)

## One-shot and few-shot task memory for Panda

The [task memory experiment](docs/TASK_MEMORY_HE.md) learns object-relative
grasp and release parameters from successful simulated demonstrations.
Its growing RBF network can fit an additional variable as a correction to
an existing task. It reuses the Panda contact program and its scripted
execution order. The force-memory experiment runs separately.

```sh
python3.11 tools/panda_task.py inspect --memory exam/task_memory/validation_v1/memory.json \
  --task B --feature dial=0.4 --feature lane=0.5
python3.11 tools/task_memory_trial.py --output exam/task_memory/my_new_trial
```

## Build & test the C++ reference

With CMake (≥ 3.20):

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Without CMake — any C++20 compiler is enough:

```sh
mkdir -p build
for t in tests/test_*.cpp; do
  c++ -std=c++20 -O2 -Iinclude -Itests "$t" -o "build/$(basename "$t" .cpp)"
done
for t in build/test_*; do "$t" || break; done
```

No external dependencies. Tested with clang (macOS) and g++ (Linux CI).
Multi-seed statistics for the papers: `tools/paper_stats.cpp` (see `paper/`).

## What's inside

```
include/usk/
  philox.h        deterministic counter RNG          se3.h        fp64 SE(3) Exp/Log
  sim.h           mock rig                           l1_embodiment.h  self-discovery
  l2_geometry.h   SE(3) EKF + contact detection      l3_vsa.h     FHRR symbolic layer
  l4_invariants.h single-demo segmentation + frames  l5_ledger.h  append-only fact ledger
  l6_compiler.h   demo -> task program, named refusals  l7_exec.h / l7_adaptive.h  executives
  arm.h / arm_lab.h        planar 3R arm + 2-D lab (exact RNE dynamics)
  arm_teach.h              teach-by-dragging -> L4/L5/L6 pipeline
  arm3d.h / arm3d_lab.h    yaw+3R arm, torque-space global identification
                           (Slotine-Li), skill memory, self-practice, safe halt
  walker.h                 terrain-adaptive walker: friction cone, water drag,
                           terrain memory, autonomous exploration, adaptive envelope
  spatial_rne.h            tree-generic GENERATED regressor (12n params)
  epistemic.h              claim ledger calculus + THE CORPUS (hash-chained
                           save/load, cross-body transfer on probation)
  certificate.h            earned braking certificates with probed coverage
  skill_algebra.h / minting.h   composable skills; the machine mints new ones
  curriculum.h             evidence-gated self-experimentation
tests/            23 gate suites (every mechanism has a test built to falsify it)
mujoco/           real-physics layers: UR5e/Panda discovery, sabotage, the
                  strawberry field mission, cross-body corpus transfer
tools/            panel_runner.py (seed panels + Clopper-Pearson bounds,
                  margin profiles), dossier.py + validate_dossier.py
                  (machine-readable safety case + independent validator)
demo/             browser ports of the above + serve.py
paper/            three paper drafts + N=50 statistics + verified related work
USK_SPEC.md       full architecture spec       PROGRESS.md   engineering log (Hebrew)
GAUNTLET.md       benchmark rules: submissions are seed-panel artifacts;
                  the reported number is the lower confidence bound
```

Stochastic mission claims are certified as DISTRIBUTIONS, not single runs:
`exam/PANEL_REPORT.md` carries N=30 seed-panel bounds (delta 0.05), every
member bit-replayable via `USK_SEED=k USK_PANEL=1`.

## Design rules that run through everything

- **Identification over assumption**: gravity, gains, friction, payload mass,
  ground friction, water drag — all identified through the robot's own
  sensors/actions, never read from the world model.
- **Declared envelopes + honest halts**: outside its validated region the
  system stops and names the violated clause ("identified motor gain ~0.03x of
  calibration — outside the declared gain envelope"), never improvises.
- **Causal gating**: payload columns freeze when the hand is empty; contact
  with a declared obstacle is an explained observation, not an anomaly.
- **Memory**: object skills (identified parameter snapshots, composable by
  linearity) and terrain regions (per-cell friction learned from slips)
  are retrieved on re-encounter — no re-learning, no re-weighing.
- **Determinism**: identical seeds give bit-identical runs; the executive
  stamps a replay hash over its decision stream.
