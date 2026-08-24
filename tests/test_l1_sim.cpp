// Wk-3/4 kill criteria on the simulated rig (USK_SPEC.md §11):
//   - per-actuator attribution correct
//   - d_hat equals ground-truth compensable rank
//   - degradation contract: uncoupled channel UNIDENTIFIED, squared channel Nonlinear
//   - Jacobian recovered, delays recovered
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/l1_embodiment.h"
#include "usk/sim.h"

using namespace usk;

int main() {
  // 4 actuators; actuator 3's coupling column == actuator 2's (shared gear) => rank 3.
  // 6 linear sensors, 1 squared (MI+/coh-), 1 uncoupled ("magnetometer").
  const int NA = 4;
  std::vector<SimChannel> ch = {
      {SimKind::Linear, {1.0, 0.0, 0.5, 0.5}, 0, 0.05},
      {SimKind::Linear, {0.0, 2.0, -1.0, -1.0}, 1, 0.05},
      {SimKind::Linear, {-0.5, 1.0, 0.0, 0.0}, 2, 0.05},
      {SimKind::Linear, {0.3, -0.4, 1.5, 1.5}, 3, 0.05},
      {SimKind::Linear, {0.0, 0.0, 1.0, 1.0}, 0, 0.05},
      {SimKind::Linear, {2.0, 1.0, 0.2, 0.2}, 1, 0.05},
      {SimKind::Squared, {1.0, 0.0, 0.0, 0.0}, 0, 0.05},
      {SimKind::Uncoupled, {}, 0, 0.3},
  };
  SimRig rig(NA, ch, /*seed=*/20260824);

  L1Report r = l1_identify(
      [&](const double* cmd, double* sens) { rig.step(cmd, sens); }, NA, rig.n_sens());

  // --- typing / degradation contract ---
  for (int c = 0; c < 6; ++c) assert(r.kind[c] == ChanKind::Linear);
  assert(r.kind[6] == ChanKind::Nonlinear);
  assert(r.kind[7] == ChanKind::Unidentified);

  // --- per-actuator attribution: coherence high iff coupling row nonzero ---
  for (int c = 0; c < 6; ++c)
    for (int i = 0; i < NA; ++i) {
      bool truth = std::fabs(ch[c].row[i]) > 1e-12;
      bool found = r.coh[c][i] > r.coh_thresh;
      if (truth != found)
        std::printf("attribution mismatch chan %d act %d coh=%.3f\n", c, i, r.coh[c][i]);
      assert(truth == found);
    }

  // --- delays recovered exactly ---
  for (int c = 0; c < 6; ++c) {
    if (r.delay[c] != ch[c].delay)
      std::printf("delay chan %d: est %d true %d\n", c, r.delay[c], ch[c].delay);
    assert(r.delay[c] == ch[c].delay);
  }

  // --- Jacobian error < 2% relative Frobenius ---
  double num = 0, den = 0;
  for (size_t k = 0; k < r.jac_rows.size(); ++k) {
    const auto& truth = ch[r.jac_rows[k]].row;
    for (int i = 0; i < NA; ++i) {
      double d = r.J[k][i] - truth[i];
      num += d * d;
      den += truth[i] * truth[i];
    }
  }
  double jerr = std::sqrt(num / den);
  std::printf("Jacobian rel Frobenius err: %.4f\n", jerr);
  assert(jerr < 0.02);

  // --- dimensionality: shared gear => compensable rank 3, not 4 ---
  std::printf("d_hat = %d, singular values:", r.d_hat);
  for (double s : r.sv) std::printf(" %.3f", s);
  std::printf("\n");
  assert(r.d_hat == 3);

  std::puts("test_l1_sim: OK");
  return 0;
}
