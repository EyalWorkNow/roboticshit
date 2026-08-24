# USK — Universal Sensorimotor Kernel

Full architecture and engineering plan: [USK_SPEC.md](USK_SPEC.md).

This repo currently implements roadmap weeks 1–2 (spec §11):

- `include/usk/philox.h` — Philox4x32-10 counter RNG, the determinism substrate (§7.6)
- `include/usk/se3.h` — fp64 SE(3)/SO(3) Exp/Log with small-angle series and a
  Shepperd-quaternion Log branch, uniformly accurate incl. θ≈π (§5.1, §7.5)
- `tests/` — known-answer + bit-replay gates; wk-2 kill criterion (round-trip < 1e-12) enforced

Build & test (host-only; CUDA device builds are Linux-rig-only, gated by `-DUSK_CUDA=ON`):

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

L0 transport onward is rig-dependent and lands per the §11 schedule.
