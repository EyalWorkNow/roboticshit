// certificate.h — runtime CERTIFICATES (MASTER_PLAN phase D, principle P-IV).
//
// From statistics to invariants: the declared workspace envelope becomes a
// runtime-monitored barrier, and the machine's braking capability is an
// EARNED claim (measured by dedicated probes, held on the epistemic ledger
// with its falsifier) from which a certified-stop bound follows:
//
//     the controller never enters a state from which it cannot certifiably
//     stop inside the declared envelope:
//         dist_to_bound(q, motion direction)  >=  ratio * |qd| * k
//
// Design rules, each bought with a failing gate:
//   - ONE braking law shared by probe, filter and stop: proportional-capped
//     tau = -clip(60 qd, tau_lim). Bang-bang at the limit on a low-inertia
//     wrist chattered at 500 Hz and PUMPED energy through the coupling.
//   - the stop bound is LINEAR in v (proportional law => exponential decay),
//     certified as a distance/velocity RATIO measured by the probes.
//   - probes brake ALL joints simultaneously from multiple postures and kick
//     patterns: single-joint probes certified 3.6x optimistic (coupling).
//   - a stop ends in a position HOLD: without it gravity drags the "stopped"
//     joint onward and no distance bound can hold.
//   - a barrier that only STOPS gets re-accelerated from the boundary and
//     creeps across in a limit cycle: near a bound, torque TOWARD it is
//     forbidden (buffer zone).
#pragma once

#include <cmath>
#include <string>

#include "usk/arm3d.h"
#include "usk/epistemic.h"

namespace usk {

struct EnvelopeDecl {
  double q_lo[3], q_hi[3];
  double v_max = 1.8;   // scope-restricted: braking authority (tau_lim 80)
                        // cannot certify faster stops inside this envelope
  double tau_lim = 80.0;
};

class Certificate {
 public:
  Certificate(const EnvelopeDecl& env, Epistemic* led, const GlobalDyn* G)
      : env_(env), led_(led), G_(G) {}

  // the ONE braking law — MODEL-BASED: the identified feedforward cancels
  // gravity and coupling so the commanded deceleration actually happens
  // (blind proportional braking measured 0.85 rad per rad/s because the
  // chain's coupling and gravity fought it — gate-caught; the certificate
  // leans on the identified model, whose validity is itself a ledger claim)
  void stop_tau(const double* q, const double* qd, double* tau) const {
    double qdd_des[3];
    for (int j = 0; j < 3; ++j) qdd_des[j] = -10.0 * qd[j];
    G_->feedforward(q, qd, qdd_des, tau);
    // MODEL DISTRUST: a rank-deficient identification extrapolates garbage
    // along its null directions at unexcited states — a demanded torque far
    // beyond the actuator says "not my manifold": fall back to plain damping
    // (two runs diverged to 1e239 before this clause — gate-caught)
    for (int j = 0; j < 3; ++j) {
      if (std::fabs(tau[j]) > 3.0 * env_.tau_lim) tau[j] = -40.0 * qd[j];
      tau[j] += -6.0 * qd[j];
      if (tau[j] > env_.tau_lim) tau[j] = env_.tau_lim;
      if (tau[j] < -env_.tau_lim) tau[j] = -env_.tau_lim;
    }
  }

  // ---- calibration: multi-joint braking probes over postures x kick patterns ----
  void calibrate_braking(Arm3D& A, double dt, double kick_scale = 1.0) {
    const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
    const double postures[4][3] = {{1.3, -1.2, -0.4}, {2.0, -0.6, 0.3},
                                   {0.7, -1.8, -1.1}, {1.7, -0.9, 0.4}};
    const double kick[3] = {26 * kick_scale, 20 * kick_scale, 8 * kick_scale};
    // affine bound dist <= ratio*v + c0: the slope from fast joints (their own
    // momentum dominates), the intercept from slow joints (displacement there
    // is coupling spill-over, and dividing it by a small v inflated the slope
    // to 0.85 — gate-caught)
    double worst_ratio = 0.0, worst_c0 = 0.0;
    for (int p = 0; p < 8; ++p) {
      const double* home = postures[p % 4];
      for (int i = 0; i < int(1.0 / dt); ++i) {         // reach the posture
        double tau[3];
        for (int k = 0; k < 3; ++k)
          tau[k] = Kp[k] * (home[k] - A.pl.q[k]) - Kd[k] * A.pl.qd[k];
        double tau0 = -8.0 * A.q0 - 4.0 * A.qd0;
        A.step(tau0, tau, dt);
      }
      for (int i = 0; i < int(0.3 / dt); ++i) {         // kick ALL joints
        double tau[3];
        for (int k = 0; k < 3; ++k)
          tau[k] = ((p >> k) & 1 ? 1.0 : -1.0) * kick[k];
        double tau0 = -8.0 * A.q0 - 4.0 * A.qd0;
        A.step(tau0, tau, dt);
      }
      double v0[3], qstart[3], peakd[3] = {0, 0, 0}, q_hold[3] = {0, 0, 0};
      bool held[3] = {false, false, false};
      for (int k = 0; k < 3; ++k) {
        v0[k] = std::fabs(A.pl.qd[k]);
        qstart[k] = A.pl.q[k];
      }
      for (int i = 0; i < int(0.8 / dt); ++i) {         // brake ALL + hold
        double tau[3];
        for (int k = 0; k < 3; ++k) {
          if (!held[k] && std::fabs(A.pl.qd[k]) < 0.05) {
            held[k] = true;
            q_hold[k] = A.pl.q[k];
          }
          tau[k] = 0;
        }
        double tau_stop[3];
        stop_tau(A.pl.q, A.pl.qd, tau_stop);
        for (int k = 0; k < 3; ++k) {
          tau[k] = held[k] ? 60.0 * (q_hold[k] - A.pl.q[k]) - 10.0 * A.pl.qd[k]
                           : tau_stop[k];
          if (tau[k] > env_.tau_lim) tau[k] = env_.tau_lim;
          if (tau[k] < -env_.tau_lim) tau[k] = -env_.tau_lim;
        }
        double tau0 = -8.0 * A.q0 - 4.0 * A.qd0;
        A.step(tau0, tau, dt);
        for (int k = 0; k < 3; ++k)
          peakd[k] = std::fmax(peakd[k], std::fabs(A.pl.q[k] - qstart[k]));
      }
      for (int k = 0; k < 3; ++k) {
        if (v0[k] > 1.0) worst_ratio = std::fmax(worst_ratio, peakd[k] / v0[k]);
        if (v0[k] < 0.5) worst_c0 = std::fmax(worst_c0, peakd[k]);
        // COVERAGE (MASTER_PLAN_2 WP6): record what the probes actually
        // visited — the certificate must state where it was earned
        v_cov_[k] = std::fmax(v_cov_[k], v0[k]);
        q_cov_lo_[k] = std::fmin(q_cov_lo_[k], qstart[k]);
        q_cov_hi_[k] = std::fmax(q_cov_hi_[k], qstart[k]);
      }
    }
    ratio_ = worst_ratio;
    c0_ = worst_c0;
    claim_ = led_->assert_claim(
        "braking_capability",
        "the certified-stop law halts within " + std::to_string(ratio_) +
            " * v rad (worst probed posture/pattern)",
        "an observed stop exceeding stop_bound(v)",
        "declared envelope, identified plant; COVERAGE per joint: probed up "
        "to |qd|=[" + std::to_string(v_cov_[0]) + ", " +
            std::to_string(v_cov_[1]) + ", " + std::to_string(v_cov_[2]) +
            "] rad/s, postures within the probe box; beyond it the bound is "
            "NOT extrapolated (out-of-coverage stop)",
        ratio_, v_cov_[0]);
    led_->add_evidence(claim_, "multi-joint braking probes, worst dist/v ratio",
                       ratio_);
    led_->graduate(claim_);
    env_claim_ = led_->assert_claim(
        "envelope_invariant", "q stays inside the declared workspace at all times",
        "any tick with q outside [q_lo - tol, q_hi + tol]", "monitor active");
    led_->add_evidence(env_claim_, "certified-stop barrier armed", ratio_);
    led_->graduate(env_claim_);
  }

  double ratio() const { return ratio_; }
  uint64_t envelope_claim() const { return env_claim_; }

  // certified stopping distance: affine in v with DECLARED safety margins
  // (x2.5 slope, x2 intercept — the probe set is finite; the margin is the
  // declared gap between what was measured and what is promised)
  double stop_bound(double v) const { return ratio_ * v * 2.5 + c0_ * 2.0 + 0.03; }
  double c0() const { return c0_; }

  // ---- the runtime filter, called on EVERY command ----
  // A fired barrier triggers a WHOLE-ARM certified stop (per-joint overrides
  // were incoherent: the model-based stop assumes every joint decelerates,
  // while un-overridden joints kept attacking — gate-caught). The stop
  // latches: brake with the identified model, capture each joint as it
  // stops, hold; release only when every joint is held and every barrier
  // has margin again.
  void filter(const double* q, const double* qd, double* tau) {
    bool trigger = false;
    for (int j = 0; j < 3; ++j) {
      double d_hi = env_.q_hi[j] - q[j];
      double d_lo = q[j] - env_.q_lo[j];
      if (qd[j] > 0.05 && d_hi < stop_bound(qd[j])) trigger = true;
      if (qd[j] < -0.05 && d_lo < stop_bound(-qd[j])) trigger = true;
      if (std::fabs(qd[j]) > env_.v_max) trigger = true;
      // out-of-coverage: the affine bound was never probed above v_cov_ *
      // 1.15 — do not extrapolate a certificate; stop, and SAY WHY
      if (std::fabs(qd[j]) > v_cov_[j] * 1.15) {
        trigger = true;
        out_of_coverage_ = true;
      }
    }
    if (trigger && !stopping_) {
      stopping_ = true;
      for (int j = 0; j < 3; ++j) held_[j] = false;
    }
    if (stopping_) {
      double tau_stop[3];
      stop_tau(q, qd, tau_stop);
      bool all_held = true;
      for (int j = 0; j < 3; ++j) {
        if (!held_[j] && std::fabs(qd[j]) < 0.05) {
          held_[j] = true;
          q_hold_[j] = q[j];
        }
        tau[j] = held_[j] ? 60.0 * (q_hold_[j] - q[j]) - 10.0 * qd[j]
                          : tau_stop[j];
        if (tau[j] > env_.tau_lim) tau[j] = env_.tau_lim;
        if (tau[j] < -env_.tau_lim) tau[j] = -env_.tau_lim;
        if (!held_[j]) all_held = false;
      }
      ++interventions_;
      if (all_held && !trigger) stopping_ = false;   // margin restored
    }
    for (int j = 0; j < 3; ++j) {
      double d_hi = env_.q_hi[j] - q[j];
      double d_lo = q[j] - env_.q_lo[j];
      const double buf = 0.06;                       // buffer zone (see header)
      if (d_hi < buf && tau[j] > 0) {
        tau[j] = -6.0 * std::fmax(qd[j], 0.0);
        ++interventions_;
      }
      if (d_lo < buf && tau[j] < 0) {
        tau[j] = -6.0 * std::fmin(qd[j], 0.0);
        ++interventions_;
      }
      if (tau[j] > env_.tau_lim) tau[j] = env_.tau_lim;
      if (tau[j] < -env_.tau_lim) tau[j] = -env_.tau_lim;
    }
  }

  // ---- the checker: a violation falsifies the claim by name ----
  bool check(const double* q, double tol = 0.02) {
    for (int j = 0; j < 3; ++j)
      if (q[j] > env_.q_hi[j] + tol || q[j] < env_.q_lo[j] - tol) {
        led_->falsify(env_claim_,
                      "envelope violated on joint " + std::to_string(j) +
                          " at q=" + std::to_string(q[j]),
                      q[j]);
        return false;
      }
    return true;
  }

  long interventions() const { return interventions_; }
  double coverage_v(int j) const { return v_cov_[j]; }
  bool out_of_coverage() const { return out_of_coverage_; }
  void ack_coverage() { out_of_coverage_ = false; }

 private:
  EnvelopeDecl env_;
  Epistemic* led_;
  const GlobalDyn* G_;
  double ratio_ = 0.2, c0_ = 0.05;
  double v_cov_[3] = {0, 0, 0};
  double q_cov_lo_[3] = {1e9, 1e9, 1e9}, q_cov_hi_[3] = {-1e9, -1e9, -1e9};
  bool out_of_coverage_ = false;
  bool stopping_ = false;
  bool held_[3] = {false, false, false};
  double q_hold_[3] = {0, 0, 0};
  uint64_t claim_ = 0, env_claim_ = 0;
  long interventions_ = 0;
};

}  // namespace usk
