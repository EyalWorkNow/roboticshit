// Wk-5 kill criterion (USK_SPEC.md §11): RIEKF NIS in the chi^2_6 95% band over a
// 10-minute simulated trace. Plus momentum-observer + CUSUM contact detection:
// zero false alarms pre-contact, detection within 50 ms of contact onset.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/l2_geometry.h"
#include "usk/philox.h"
#include "usk/se3.h"

using namespace usk;

static double gauss(Rng& rng) {
  double u1 = rng.u01(), u2 = rng.u01();
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

int main() {
  Rng rng(555);

  // ---------- 1) pose filter consistency over 10 simulated minutes ----------
  // truth: twist random walk (matches the filter model), pose observed at 100 Hz
  const double dt = 1e-3;
  const int TICKS = 600'000;               // 10 min at 1 kHz
  const double q_twist = 1e-4;             // twist RW intensity (per s)
  const double q_pose = 1e-9;              // conditioning jitter
  const double rn = 1e-6;                  // pose obs noise variance (per axis)
  SE3 Xt{eye(), {0.5, -0.2, 1.0}};
  Twist xit{{0.05, -0.02, 0.03}, {0.1, 0.05, -0.08}};

  Se3Ekf ekf;
  ekf.X = Xt;  // start at truth with matching prior
  ekf.xi = xit;
  ekf.init(1e-6, 1e-4);

  // chi^2_6 quantiles: 2.5% = 1.2373, 97.5% = 14.4494
  int n_upd = 0, in_band = 0;
  for (int t = 0; t < TICKS; ++t) {
    double sq = std::sqrt(q_twist * dt);
    xit.w = add(xit.w, {sq * gauss(rng), sq * gauss(rng), sq * gauss(rng)});
    xit.v = add(xit.v, {sq * gauss(rng), sq * gauss(rng), sq * gauss(rng)});
    Xt = se3_mul(Xt, se3_exp({scale(xit.w, dt), scale(xit.v, dt)}));

    ekf.predict(dt, q_pose, q_twist);
    if (t % 10 == 0) {  // 100 Hz observations
      double s = std::sqrt(rn);
      Twist n{{s * gauss(rng), s * gauss(rng), s * gauss(rng)},
              {s * gauss(rng), s * gauss(rng), s * gauss(rng)}};
      ekf.update(se3_mul(Xt, se3_exp(n)), rn);
      ++n_upd;
      if (ekf.last_nis > 1.2373 && ekf.last_nis < 14.4494) ++in_band;
    }
  }
  double frac = double(in_band) / n_upd;
  Twist err = se3_log(se3_mul(se3_inv(ekf.X), Xt));
  std::printf("NIS in-band: %.4f (%d updates), final pose err: rot %.2e trans %.2e\n",
              frac, n_upd, norm(err.w), norm(err.v));
  assert(frac > 0.93 && frac < 0.97);      // consistent, neither over- nor under-confident
  assert(norm(err.w) < 1e-2 && norm(err.v) < 1e-2);

  // ---------- 2) momentum observer + CUSUM contact detection ----------
  // 2-DOF gravity-free plant M qddot = tau + tau_ext; contact = 2 N step on joint 1 at t=5 s
  const int T2 = 10'000;                   // 10 s at 1 kHz
  const int T_CONTACT = 5'000;
  std::vector<double> M = {1.5, 0.8};
  std::vector<double> qd(2, 0), tau(2), text(2, 0);
  MomentumObserver mo;
  mo.init(M, /*gain=*/50.0);
  Cusum cs;

  int detect_tick = -1;
  for (int t = 0; t < T2; ++t) {
    double ts = t * dt;
    tau[0] = 0.5 * std::sin(2 * 3.14159265358979323846 * 1.0 * ts);   // some commanded motion
    tau[1] = 0.3 * std::sin(2 * 3.14159265358979323846 * 0.7 * ts);
    text[0] = (t >= T_CONTACT) ? 2.0 : 0.0;
    for (int i = 0; i < 2; ++i) qd[i] += (tau[i] + text[i]) / M[i] * dt;
    double qd_meas[2] = {qd[0] + 0.002 * gauss(rng), qd[1] + 0.002 * gauss(rng)};
    const auto& r = mo.step(tau.data(), qd_meas, dt);
    double rnorm = std::sqrt(r[0] * r[0] + r[1] * r[1]);

    if (t < 2000) {
      cs.calibrate_sample(rnorm);
      if (t == 1999) cs.finish_calibration();
    } else if (cs.step(rnorm)) {
      if (t < T_CONTACT) {
        std::printf("FALSE ALARM at t=%d\n", t);
        assert(false);
      }
      detect_tick = t;
      break;
    }
  }
  assert(detect_tick > 0);
  int latency_ms = detect_tick - T_CONTACT;
  std::printf("contact detected %d ms after onset, zero false alarms\n", latency_ms);
  assert(latency_ms < 50);

  std::puts("test_l2_sim: OK");
  return 0;
}
