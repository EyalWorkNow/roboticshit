#pragma once
// L3 Symbolic Binding: FHRR hypervectors, host reference (USK_SPEC.md §4-L3, §5.12).
// Representation: D phases (fp32). bind = phase add (exact unbind), bundle = phasor
// sum, similarity = mean cos(dphase). Fractional Power Encoding of frame-relative
// Log-coordinates: v(c) = bind_j( base_j ^ (c_j/sigma_j) ) => similarity is a product
// of sinc kernels sin(pi d)/(pi d), d = dc_j/sigma_j (§5.12, falsifier unit-tested).
// CALIBRATION RULE: sigma_j must be 2x the tolerance band, NOT the band itself —
// sinc hits zero exactly at d=1, so band-edge poses would be undecodable. With
// sigma = 2*tol the band edge sits at sinc(1/2) ~ 0.64. (Found by the falsifier test.)
// Capacity contract: bundling k of N decodable while k <~ D/(2 ln N); ledger caps k<=64.
#include <cmath>
#include <cstdint>
#include <vector>

#include "usk/philox.h"

namespace usk {

struct HV {
  std::vector<float> ph;  // phases in (-pi, pi]
};

class Vsa {
 public:
  explicit Vsa(int D = 8192, uint64_t seed = 1) : D_(D), rng_(seed) {}
  int dim() const { return D_; }

  HV random_hv() {
    HV v;
    v.ph.resize(D_);
    for (int i = 0; i < D_; ++i) v.ph[i] = static_cast<float>(rng_.uniform(-3.14159265358979323846, 3.14159265358979323846));
    return v;
  }

  static HV bind(const HV& a, const HV& b) {
    HV o;
    o.ph.resize(a.ph.size());
    for (size_t i = 0; i < a.ph.size(); ++i) o.ph[i] = wrap(a.ph[i] + b.ph[i]);
    return o;
  }
  static HV unbind(const HV& a, const HV& b) {  // exact inverse of bind(.,b)
    HV o;
    o.ph.resize(a.ph.size());
    for (size_t i = 0; i < a.ph.size(); ++i) o.ph[i] = wrap(a.ph[i] - b.ph[i]);
    return o;
  }
  static HV bundle(const std::vector<const HV*>& xs) {
    HV o;
    size_t D = xs[0]->ph.size();
    o.ph.resize(D);
    for (size_t i = 0; i < D; ++i) {
      double re = 0, im = 0;
      for (const HV* x : xs) { re += std::cos(x->ph[i]); im += std::sin(x->ph[i]); }
      o.ph[i] = static_cast<float>(std::atan2(im, re));
    }
    return o;
  }
  static double sim(const HV& a, const HV& b) {
    double s = 0;
    for (size_t i = 0; i < a.ph.size(); ++i) s += std::cos(double(a.ph[i]) - b.ph[i]);
    return s / double(a.ph.size());
  }

  // FPE: 6 base vectors (one per Log-coordinate), bandwidths sigma (envelope resolution)
  struct FpeBasis { HV base[6]; double sigma[6]; };
  FpeBasis make_fpe_basis(const double sigma[6]) {
    FpeBasis B;
    for (int j = 0; j < 6; ++j) { B.base[j] = random_hv(); B.sigma[j] = sigma[j]; }
    return B;
  }
  static HV fpe_encode(const double c[6], const FpeBasis& B) {
    HV o;
    size_t D = B.base[0].ph.size();
    o.ph.assign(D, 0.0f);
    for (int j = 0; j < 6; ++j) {
      double a = c[j] / B.sigma[j];
      for (size_t i = 0; i < D; ++i) o.ph[i] = wrap(o.ph[i] + static_cast<float>(a * B.base[j].ph[i]));
    }
    return o;
  }

  // item memory: brute-force nearest with ambiguity contract (§4-L3 failure modes)
  struct QueryResult { int idx; double best, margin; bool ambiguous; };
  int intern(HV v) { mem_.push_back(std::move(v)); return static_cast<int>(mem_.size()) - 1; }
  QueryResult query(const HV& q, double delta = 0.02) const {
    double b1 = -2, b2 = -2;
    int bi = -1;
    for (size_t i = 0; i < mem_.size(); ++i) {
      double s = sim(q, mem_[i]);
      if (s > b1) { b2 = b1; b1 = s; bi = static_cast<int>(i); }
      else if (s > b2) b2 = s;
    }
    return {bi, b1, b1 - b2, (b1 - b2) < delta};
  }

 private:
  static float wrap(float x) {
    while (x > static_cast<float>(3.14159265358979323846)) x -= static_cast<float>(2 * 3.14159265358979323846);
    while (x <= static_cast<float>(-3.14159265358979323846)) x += static_cast<float>(2 * 3.14159265358979323846);
    return x;
  }
  int D_;
  Rng rng_;
  std::vector<HV> mem_;
};

}  // namespace usk
