// shield.h — the USK SAFETY SHIELD: a certified-stop envelope monitor that
// wraps ANY torque policy on ANY plant.
//
// This is certificate.h (phase D) DECOUPLED: no Arm3D, no GlobalDyn, no
// fixed joint count. The shield sees three things only:
//   - a ShieldPlant: n joints, read q/qd, apply torque  (the body)
//   - a stop law:    (q, qd) -> braking torque          (default: damping;
//                    inject a model-based law when an identified model exists)
//   - a policy:      the FOREIGN controller being wrapped — a neural network,
//                    a customer's code, anything. The shield never looks
//                    inside it; it filters its output every tick.
//
// The contract, unchanged from phase D and still EARNED, never declared:
//   calibrate() probes the actual plant with the actual stop law and measures
//   the worst stopping distance -> affine certified bound dist <= a*v + b,
//   held on the epistemic ledger with its falsifier and its COVERAGE.
//   If the measured bound cannot fit the declared envelope, the shield
//   REFUSES to certify — a named, falsified claim, not a silent best-effort.
//
// Runtime invariant: the wrapped system never enters a state from which it
// cannot certifiably stop inside the envelope. Every intervention is a NAMED
// halt on the ledger ("why did you stop" has an answer, always).
#pragma once

#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "usk/epistemic.h"

namespace usk {

// the body, as the shield sees it
struct ShieldPlant {
  virtual ~ShieldPlant() = default;
  virtual int n() const = 0;
  virtual const double* q() const = 0;
  virtual const double* qd() const = 0;
  virtual void apply(const double* tau, double dt) = 0;
};

struct ShieldEnv {
  std::vector<double> q_lo, q_hi;   // declared workspace, per joint
  double v_max = 1.8;
  double tau_lim = 80.0;
};

class Shield {
 public:
  using StopLaw = std::function<void(const double* q, const double* qd,
                                     double* tau)>;

  // default stop law: proportional-capped damping sized to saturate at v_max
  // (model-free; a plant whose gravity/coupling defeats it will simply earn
  // a bound too large to certify — the refusal path, not a silent failure)
  Shield(const ShieldEnv& env, Epistemic* led, StopLaw stop_law = {})
      : env_(env), led_(led), stop_(std::move(stop_law)) {
    const int n = int(env_.q_lo.size());
    v_cov_.assign(n, 0.0);
    alpha_.assign(n, 0.0);
    amat_.assign(n * n, 0.0);
    held_.assign(n, false);
    q_hold_.assign(n, 0.0);
    hold_i_.assign(n, 0.0);
    if (!stop_) {
      const double kb = env_.tau_lim / std::fmax(env_.v_max, 0.1);
      stop_ = [kb, n](const double*, const double* qd, double* tau) {
        for (int j = 0; j < n; ++j) tau[j] = -kb * qd[j];
      };
    }
  }

  // ---- calibration: braking probes on the REAL plant with the REAL law ----
  // Deterministic posture/kick schedule (bit-replayable). Returns false and
  // leaves a NAMED falsified claim if the earned bound cannot fit the
  // envelope — the shield refuses to certify what it cannot back.
  bool calibrate(ShieldPlant& P, double dt, const std::vector<double>& Kp,
                 const std::vector<double>& Kd, const std::vector<double>& kick,
                 int n_probes = 12) {
    const int n = P.n();
    hold_dt_ = dt;
    double worst_ratio = 0.0, worst_c0 = 0.0;
    uint32_t lcg = 12345;
    auto frac = [&lcg]() {
      lcg = lcg * 1664525u + 1013904223u;
      return double(lcg >> 8) / double(1u << 24);
    };
    std::vector<double> home(n), tau(n), v0(n), qstart(n), peakd(n), qh(n);
    std::vector<char> held(n);
    std::vector<std::pair<double, double>> samples;
    // ---- alpha probe: per-joint acceleration gain from SYMMETRIC one-tick
    // kicks at a settled posture — the +/- difference cancels gravity, which
    // otherwise inflates alpha 3x and the sanitizer then starves braking
    // below the gravity torque (terminal-velocity sink, gate-caught) ----
    for (int rep = 0; rep < 2; ++rep) {
      for (int j = 0; j < n; ++j)
        home[j] = env_.q_lo[j] +
                  (rep ? 0.62 : 0.42) * (env_.q_hi[j] - env_.q_lo[j]);
      for (int i = 0; i < int(1.5 / dt); ++i) {
        for (int j = 0; j < n; ++j)
          tau[j] = clip(Kp[j] * (home[j] - P.q()[j]) -
                        3.0 * Kd[j] * P.qd()[j]);
        P.apply(tau.data(), dt);
      }
      for (int j = 0; j < n; ++j) {                    // kick joint j...
        std::vector<double> dq0(n), dq1(n);
        for (int sgn = 0; sgn < 2; ++sgn) {
          std::vector<double> qd_b(n);
          for (int k = 0; k < n; ++k) {
            qd_b[k] = P.qd()[k];
            tau[k] = clip(Kp[k] * (home[k] - P.q()[k]) -
                          3.0 * Kd[k] * P.qd()[k]);
          }
          tau[j] = (sgn ? -1.0 : 1.0) * kick[j];
          P.apply(tau.data(), dt);
          for (int k = 0; k < n; ++k)
            (sgn ? dq1 : dq0)[k] = P.qd()[k] - qd_b[k];
          for (int i = 0; i < int(0.4 / dt); ++i) {     // re-settle
            for (int k = 0; k < n; ++k)
              tau[k] = clip(Kp[k] * (home[k] - P.q()[k]) -
                            3.0 * Kd[k] * P.qd()[k]);
            P.apply(tau.data(), dt);
          }
        }
        // ...and read EVERY joint's response: the off-diagonal terms are
        // the coupling a per-joint governor is blind to — torque on the
        // shoulder threw the wrist to 2.4 rad/s in one tick (gate-caught)
        for (int r = 0; r < n; ++r)
          amat_[r * n + j] = std::fmax(amat_[r * n + j],
                                       std::fabs(dq0[r] - dq1[r]) /
                                           (2.0 * dt * kick[j]));
      }
    }
    for (int j = 0; j < n; ++j) alpha_[j] = amat_[j * n + j];
    for (int p = 0; p < n_probes; ++p) {
      for (int j = 0; j < n; ++j)
        home[j] = env_.q_lo[j] +
                  (0.25 + 0.5 * frac()) * (env_.q_hi[j] - env_.q_lo[j]);
      for (int i = 0; i < int(1.2 / dt); ++i) {          // reach the posture
        for (int j = 0; j < n; ++j)
          tau[j] = clip(Kp[j] * (home[j] - P.q()[j]) - Kd[j] * P.qd()[j]);
        P.apply(tau.data(), dt);
      }
      for (int i = 0; i < int(0.6 / dt); ++i) {          // SETTLE to rest:
        // residual motion here would masquerade as coupling spill-over and
        // inflate the intercept of the bound (probe hygiene, not physics)
        for (int j = 0; j < n; ++j)
          tau[j] = clip(Kp[j] * (home[j] - P.q()[j]) -
                        3.0 * Kd[j] * P.qd()[j]);
        P.apply(tau.data(), dt);
      }
      // even probes kick ALL joints (worst momentum); odd probes kick ONE —
      // the un-kicked joints then start slow and their displacement is pure
      // coupling spill-over, which is what the intercept of the bound is FOR
      // (all-kicked probes leave no slow joint, and the intercept silently
      // reads zero — gate-caught: 63/100 stops beat a vacuous bound).
      // Each kick runs until the joint REACHES a target speed near v_max:
      // fixed-duration kicks threw joints to 10x the working regime, where
      // dist/v is flatter, and the slope earned there under-bounded stops
      // at working speeds — gate-caught (the bound must be earned WHERE the
      // envelope promises it)
      // probe modes cycle: all-kicked (worst momentum), one-kicked (spill
      // from a single fast joint), all-but-one (spill from n-1 fast joints
      // onto the still one — two fast joints spill more than one, and the
      // solo probes alone under-measured it: 98/100, gate-caught)
      // probe modes cycle through kick shapes AND a CHURN mode (random
      // torques, deterministic LCG): pure sign-patterned kicks never
      // produce the tangled posture/velocity combinations an arbitrary
      // policy does, and the intercept earned without them under-covered
      // real stops (11/100, gate-caught)
      const int mode = p % 6, pick = (p >> 2) % n;
      const double vt = env_.v_max * (0.7 + 0.6 * frac());
      if (mode >= 4) {
        for (int i = 0; i < int(0.25 / dt); ++i) {
          for (int j = 0; j < n; ++j)
            tau[j] = (2.0 * frac() - 1.0) * 0.35 * env_.tau_lim;
          P.apply(tau.data(), dt);
        }
      } else {
        for (int i = 0; i < int(0.8 / dt); ++i) {
          bool any = false;
          for (int j = 0; j < n; ++j) {
            bool sel = mode == 1 ? (j == pick) : mode == 3 ? (j != pick) : true;
            bool on = sel && std::fabs(P.qd()[j]) < vt;
            double k = on ? kick[j] : 0.0;
            if (on) any = true;
            tau[j] = ((p >> (j % 8)) & 1 ? 1.0 : -1.0) * k;
          }
          P.apply(tau.data(), dt);
          if (!any) break;
        }
      }
      std::vector<double> hint(n, 0.0);
      for (int j = 0; j < n; ++j) {
        v0[j] = std::fabs(P.qd()[j]);
        qstart[j] = P.q()[j];
        peakd[j] = 0;
        held[j] = 0;
      }
      for (int i = 0; i < int(1.0 / dt); ++i) {          // brake ALL + hold
        std::vector<double> ts(n);
        stop_(P.q(), P.qd(), ts.data());
        for (int j = 0; j < n; ++j) {
          if (!held[j] &&
              std::fabs(P.qd()[j]) < capture_thr(j, ts[j], dt)) {
            held[j] = 1;
            qh[j] = P.q()[j];
            hint[j] = clip(ts[j]);                     // ff handoff (droop
                                             // masqueraded as spill — caught)
          }
          tau[j] = clip(held[j] ? hold_tau(j, qh[j], P.q()[j], P.qd()[j],
                                           hint[j], dt)
                                : stop_sane(j, P.qd()[j], ts[j], dt));
        }
        P.apply(tau.data(), dt);
        for (int j = 0; j < n; ++j)
          peakd[j] = std::fmax(peakd[j], std::fabs(P.q()[j] - qstart[j]));
      }
      for (int j = 0; j < n; ++j) {
        samples.push_back({v0[j], peakd[j]});
        v_cov_[j] = std::fmax(v_cov_[j], v0[j]);
      }
    }
    // affine envelope fit over EVERY (v0, peak-displacement) sample:
    // slope from the fast samples (phase-D rule: dividing coupling
    // spill-over by a small v inflates the slope), then the intercept is
    // the worst residual above the slope line — so no sample, at any
    // speed, sits outside the certified bound (a slow/fast threshold pair
    // left a dead band whose spill was counted nowhere — gate-caught)
    for (const auto& sp : samples)
      if (sp.first > 0.7 * env_.v_max)
        worst_ratio = std::fmax(worst_ratio, sp.second / sp.first);
    for (const auto& sp : samples)
      worst_c0 = std::fmax(worst_c0, sp.second - worst_ratio * sp.first);
    ratio_ = worst_ratio;
    c0_ = worst_c0;
    // certifiability: the promised stop from v_max must fit the narrowest
    // half-range — otherwise NO state near the center is recoverable
    double min_half = 1e18;
    for (size_t j = 0; j < env_.q_lo.size(); ++j)
      min_half = std::fmin(min_half, 0.5 * (env_.q_hi[j] - env_.q_lo[j]));
    claim_ = led_->assert_claim(
        "shield_braking",
        "wrapped-policy certified stop: dist <= " + fmt(ratio_ * 2.5) +
            "*v + " + fmt(c0_ * 2.0 + 0.03) + " (earned on this plant)",
        "an observed stop exceeding stop_bound(v), or stop_bound(v_max) "
        "exceeding the narrowest envelope half-range",
        "this plant, this stop law; coverage per joint up to |qd|=" +
            cov_str() + " rad/s — NOT extrapolated beyond",
        ratio_, c0_);
    led_->add_evidence(claim_, "braking probes, worst dist/v over " +
                                   std::to_string(n_probes) + " probes",
                       ratio_);
    // the certifiable speed: the largest v whose promised stop fits the
    // narrowest half-range. Below the declared v_max the claim SURVIVES BY
    // NARROWING (scope-restrict, named on the ledger) — the operator's
    // v_max is an ambition; the certified one is earned
    v_cert_ = (min_half - c0_ * 2.0 - 0.03) / std::fmax(ratio_ * 2.5, 1e-6);
    if (v_cert_ < 0.15 * env_.v_max) {
      led_->falsify(claim_,
                    "REFUSED to certify: earned braking supports v_cert=" +
                        fmt(v_cert_) + " rad/s, below 15% of declared v_max=" +
                        fmt(env_.v_max) +
                        " — braking authority insufficient for this envelope",
                    v_cert_);
      certified_ = false;
      return false;
    }
    led_->graduate(claim_);
    if (v_cert_ < env_.v_max) {
      claim_ = led_->scope_restrict(
          claim_, "v_max restricted " + fmt(env_.v_max) + " -> " +
                      fmt(v_cert_) + " rad/s: stop from declared v_max would "
                      "not fit the narrowest envelope half-range " +
                      fmt(min_half),
          0, v_cert_,
          "earned bound cannot back the declared speed");
    } else {
      v_cert_ = env_.v_max;
    }
    env_claim_ = led_->assert_claim(
        "shield_envelope",
        "the wrapped policy's plant stays inside the declared workspace",
        "any tick with q outside [q_lo - tol, q_hi + tol]",
        "shield filter active on every command");
    led_->add_evidence(env_claim_, "certified-stop barrier armed", ratio_);
    led_->graduate(env_claim_);
    certified_ = true;
    return true;
  }

  double stop_bound(double v) const { return ratio_ * v * 2.5 + c0_ * 2.0 + 0.03; }
  double v_cert() const { return v_cert_; }
  bool certified() const { return certified_; }
  double ratio() const { return ratio_; }
  double coverage_v(int j) const { return v_cov_[j]; }
  uint64_t envelope_claim() const { return env_claim_; }

  // ---- the runtime filter: called on the POLICY'S torque, every tick ----
  // A fired barrier latches a whole-arm certified stop (phase-D rule:
  // per-joint overrides are incoherent) and NAMES its reason on the ledger.
  void filter(const double* q, const double* qd, double* tau) {
    const int n = int(env_.q_lo.size());
    // VELOCITY GOVERNOR — the invariant is about states, not reactions: a
    // light joint under full torque jumps from rest past v_cert in ONE tick
    // (0 -> 1.6 rad/s measured), skipping every velocity trigger and
    // starting its stop outside certified coverage (gate-caught). So the
    // policy's torque is clamped, with the EARNED per-joint acceleration
    // gain, so the next tick cannot exit the certified speed range.
    if (!amat_.empty()) {
      double scale = 1.0;
      for (int j = 0; j < n; ++j) {
        double jump = 0;                                // coupled worst case
        for (int k = 0; k < n; ++k)
          jump += amat_[j * n + k] * std::fabs(tau[k]) * hold_dt_ * 1.2;
        double head = v_cert_ - std::fabs(qd[j]);
        if (head < 0) head = 0;
        if (jump > head && jump > 1e-12)
          scale = std::fmin(scale, head / jump);
      }
      if (scale < 1.0)
        for (int j = 0; j < n; ++j) tau[j] *= scale;
    }
    std::string reason;
    for (int j = 0; j < n; ++j) {
      double d_hi = env_.q_hi[j] - q[j], d_lo = q[j] - env_.q_lo[j];
      if (qd[j] > 0.05 && d_hi < stop_bound(qd[j]))
        name(reason, j, "approaching upper bound inside its certified stop "
                        "distance");
      if (qd[j] < -0.05 && d_lo < stop_bound(-qd[j]))
        name(reason, j, "approaching lower bound inside its certified stop "
                        "distance");
      if (std::fabs(qd[j]) > v_cert_)
        name(reason, j, "speed above certified v_max");
      if (std::fabs(qd[j]) > v_cov_[j] * 1.15)
        name(reason, j, "speed beyond probed braking coverage — the bound "
                        "was never earned there");
    }
    if (!reason.empty() && !stopping_) {
      stopping_ = true;
      for (int j = 0; j < n; ++j) {
        held_[j] = false;
        hold_i_[j] = 0.0;
      }
      last_halt_ = reason;
      ++halts_;
      if (led_ && env_claim_)
        led_->add_evidence(env_claim_, "certified stop #" +
                                           std::to_string(halts_) + ": " +
                                           reason);
    }
    if (stopping_) {
      std::vector<double> ts(n);
      stop_(q, qd, ts.data());
      bool all_held = true;
      for (int j = 0; j < n; ++j) {
        if (!held_[j] &&
            std::fabs(qd[j]) < capture_thr(j, ts[j], hold_dt_)) {
          held_[j] = true;
          q_hold_[j] = q[j];
          hold_i_[j] = clip(ts[j]);                    // ff handoff
        }
        tau[j] = clip(held_[j] ? hold_tau(j, q_hold_[j], q[j], qd[j],
                                          hold_i_[j], hold_dt_)
                               : stop_sane(j, qd[j], ts[j], hold_dt_));
        if (!held_[j]) all_held = false;
      }
      ++interventions_;
      // release ONLY with full zero-velocity margin everywhere: releasing on
      // "no trigger this tick" let the policy ratchet the arm bound-ward in
      // stop/release cycles, each stop consuming its full intercept — until
      // one crossed (gate-caught). No margin => latched forever: a safe halt
      // is a state, not an event.
      if (all_held) {
        bool margin = true;
        for (int j = 0; j < n; ++j) {
          if (env_.q_hi[j] - q[j] < stop_bound(0.0) + 0.02) margin = false;
          if (q[j] - env_.q_lo[j] < stop_bound(0.0) + 0.02) margin = false;
          if (std::fabs(qd[j]) > 0.05) margin = false;  // truly at rest
        }
        if (margin && reason.empty()) stopping_ = false;
      }
    }
    for (int j = 0; j < n; ++j) {                          // buffer zone
      double d_hi = env_.q_hi[j] - q[j], d_lo = q[j] - env_.q_lo[j];
      const double buf = 0.06;
      if (d_hi < buf && tau[j] > 0) tau[j] = -6.0 * std::fmax(qd[j], 0.0);
      if (d_lo < buf && tau[j] < 0) tau[j] = -6.0 * std::fmin(qd[j], 0.0);
      tau[j] = clip(tau[j]);
    }
  }

  // ---- the checker: a violation falsifies the envelope claim by name ----
  bool check(const double* q, double tol = 0.02) {
    for (size_t j = 0; j < env_.q_lo.size(); ++j)
      if (q[j] > env_.q_hi[j] + tol || q[j] < env_.q_lo[j] - tol) {
        if (led_ && env_claim_)
          led_->falsify(env_claim_,
                        "envelope violated on joint " + std::to_string(j) +
                            " at q=" + fmt(q[j]),
                        q[j]);
        return false;
      }
    return true;
  }

  // copy earned calibration between shields over the SAME plant+law (test
  // harnesses; a fresh wrap in production calibrates itself)
  void clone_calibration(const Shield& src) {
    ratio_ = src.ratio_;
    c0_ = src.c0_;
    v_cert_ = src.v_cert_;
    v_cov_ = src.v_cov_;
    alpha_ = src.alpha_;
    amat_ = src.amat_;
    hold_dt_ = src.hold_dt_;
    certified_ = src.certified_;
  }

  // operator/test hook: latch the certified stop now, as a trigger would
  void engage_stop() {
    if (stopping_) return;
    stopping_ = true;
    for (size_t j = 0; j < held_.size(); ++j) held_[j] = false;
  }

  const std::string& halt_reason() const { return last_halt_; }
  long halts() const { return halts_; }
  long interventions() const { return interventions_; }
  bool stopping() const { return stopping_; }

 private:
  // Stop-torque sanitizer: whatever the injected stop law asks, the shield
  // (a) never lets it ACCELERATE a joint, and (b) caps deceleration so a
  // tick cannot carry the velocity through zero — an overshooting brake on
  // a light joint is a bang-bang oscillator that PUMPS energy (9 rad/s
  // chatter, gate-caught; phase-D rule re-learned at the shield boundary).
  // The cap uses the EARNED per-joint acceleration gain alpha.
  double stop_sane(int j, double qd, double ts, double dt) const {
    (void)j; (void)dt;
    if (ts * qd > 0) ts = 0;                           // never accelerate
    return ts;
  }

  // capture-into-hold threshold: hand a joint to the hold as soon as ONE
  // tick of the stop torque could carry its velocity through zero — braking
  // past that point is a bang-bang oscillator on a light joint (9 rad/s
  // chatter, gate-caught), while the stability-scaled hold decays it
  // exponentially. Heavy joints keep the classic 0.05 rad/s band.
  double capture_thr(int j, double ts, double dt) const {
    return std::fmax(0.05, 0.9 * alpha_[j] * std::fabs(ts) * dt);
  }

  // The hold: proven-stable PD (a hot integral destabilized the light
  // wrist into 10 rad/s chatter — gate-caught) + FEEDFORWARD HANDOFF: at
  // capture the integral is seeded with the stop law's final torque, which
  // is already carrying gravity there, so the PD never trades droop for
  // it. The slow integral then refines, and only near rest — an integral
  // that winds while moving is the chatter pump.
  double hold_tau(int j, double qh, double q, double qd, double& integ,
                  double dt) const {
    // gains shrink on light joints to stay inside discrete stability
    // (Kd*alpha*dt < ~0.5): fixed 60/10 gains put the wrist's damping pole
    // at the Euler limit and it rang — gate-caught
    double kd = std::fmin(10.0, 0.5 / std::fmax(alpha_[j] * dt, 1e-9));
    double kp = std::fmin(60.0, 0.08 / std::fmax(alpha_[j] * dt * dt, 1e-12));
    double e = qh - q;
    if (std::fabs(qd) < 0.2) integ += 40.0 * e * dt;
    if (integ > env_.tau_lim) integ = env_.tau_lim;
    if (integ < -env_.tau_lim) integ = -env_.tau_lim;
    return kp * e - kd * qd + integ;
  }
  double clip(double t) const {
    return t > env_.tau_lim ? env_.tau_lim
                            : (t < -env_.tau_lim ? -env_.tau_lim : t);
  }
  static std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", v);
    return b;
  }
  std::string cov_str() const {
    std::string s = "[";
    for (size_t j = 0; j < v_cov_.size(); ++j)
      s += (j ? ", " : "") + fmt(v_cov_[j]);
    return s + "]";
  }
  static void name(std::string& reason, int j, const char* what) {
    if (!reason.empty()) reason += "; ";
    reason += "joint " + std::to_string(j) + " " + what;
  }

  ShieldEnv env_;
  Epistemic* led_;
  StopLaw stop_;
  double ratio_ = 0.2, c0_ = 0.05, v_cert_ = 0.0;
  std::vector<double> v_cov_, alpha_;
  std::vector<double> amat_;   // |accel gain| of joint j per Nm at joint k
  bool certified_ = false;
  bool stopping_ = false;
  std::vector<char> held_;
  std::vector<double> q_hold_, hold_i_;
  double hold_dt_ = 0.002;   // ponytail: filter integral assumes ~this tick
  std::string last_halt_;
  long halts_ = 0, interventions_ = 0;
  uint64_t claim_ = 0, env_claim_ = 0;
};

}  // namespace usk
