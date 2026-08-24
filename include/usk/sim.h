#pragma once
// Simulated rig for developing L1 without hardware (USK_SPEC.md §11 wk 3-4).
// Presents uninterpreted channels exactly as L0 would: the identifier sees only
// step(cmd)->sensors. Ground truth is exposed for TESTS ONLY.
//
// Channel kinds it can synthesize:
//   Linear      s_c(t) = row · a(t - delay) + noise      (the identifiable case)
//   Squared     s_c(t) = (row · a(t - delay))^2 + noise  (MI+ / coherence- case)
//   Uncoupled   s_c(t) = noise                           (must end up UNIDENTIFIED)
//
// ponytail: pure transport delay only, no actuator lag/backlash — those land with
// the real rig; the sim's job is to give L1's detectors unambiguous ground truth.
#include <cstring>
#include <vector>

#include "usk/philox.h"

namespace usk {

enum class SimKind { Linear, Squared, Uncoupled };

struct SimChannel {
  SimKind kind;
  std::vector<double> row;  // coupling row over actuators (empty for Uncoupled)
  int delay;                // ticks
  double noise_sigma;
};

class SimRig {
 public:
  SimRig(int n_act, std::vector<SimChannel> channels, uint64_t seed)
      : n_act_(n_act), ch_(std::move(channels)), rng_(seed) {
    int max_d = 0;
    for (auto& c : ch_) max_d = c.delay > max_d ? c.delay : max_d;
    hist_.assign(static_cast<size_t>(max_d + 1) * n_act_, 0.0);
  }

  int n_act() const { return n_act_; }
  int n_sens() const { return static_cast<int>(ch_.size()); }
  const SimChannel& truth(int c) const { return ch_[c]; }  // tests only

  void step(const double* cmd, double* sens) {
    // shift history (newest at slot 0)
    size_t slots = hist_.size() / n_act_;
    std::memmove(hist_.data() + n_act_, hist_.data(), (slots - 1) * n_act_ * sizeof(double));
    std::memcpy(hist_.data(), cmd, n_act_ * sizeof(double));
    for (size_t c = 0; c < ch_.size(); ++c) {
      const auto& C = ch_[c];
      double y = 0;
      if (C.kind != SimKind::Uncoupled) {
        const double* a = hist_.data() + static_cast<size_t>(C.delay) * n_act_;
        for (int i = 0; i < n_act_; ++i) y += C.row[i] * a[i];
        if (C.kind == SimKind::Squared) y = y * y;
      }
      sens[c] = y + C.noise_sigma * gauss();
    }
  }

 private:
  double gauss() {  // Box-Muller, deterministic via Philox
    double u1 = rng_.u01(), u2 = rng_.u01();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  int n_act_;
  std::vector<SimChannel> ch_;
  std::vector<double> hist_;  // delay line of past commands
  Rng rng_;
};

}  // namespace usk
