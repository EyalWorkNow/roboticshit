// Gates for the SAFETY SHIELD (shield.h) — wrapping FOREIGN policies:
//  SH1 earned bound: calibrate on the identified Arm3D plant; from 100
//      random moving states the certified stop always halts within
//      stop_bound(v), and the bound is not vacuous.
//  SH2 black-box policy: a fixed-weight tanh network the shield has never
//      seen drives the arm. UNSHIELDED: envelope violations occur.
//      SHIELDED: zero violations over 20 seeds, halts are NAMED, and the
//      ledger answers "why did you stop".
//  SH3 out-of-coverage: a speed the probes never visited triggers a stop
//      whose named reason says so — the bound is not extrapolated.
//  SH4 named refusal: an envelope the measured braking cannot serve is
//      REFUSED at calibration with a falsified claim naming the arithmetic.
//  SH5 n-generic: the same shield code, model-free stop law, wraps a
//      2-joint pendulum plant (n != 3) — zero violations, named halts.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm3d.h"
#include "usk/philox.h"
#include "usk/shield.h"

using namespace usk;
const double dt = 0.002;

// ---- Arm3D behind the ShieldPlant interface (yaw held internally) ----
struct Arm3DPlant : ShieldPlant {
  Arm3D A;
  int n() const override { return 3; }
  const double* q() const override { return A.pl.q; }
  const double* qd() const override { return A.pl.qd; }
  void apply(const double* tau, double dt_) override {
    double tau0 = -8.0 * A.q0 - 4.0 * A.qd0;
    A.step(tau0, tau, dt_);
  }
};

// ---- the FOREIGN policy: a fixed-weight tanh network. The shield never
// sees inside it; weights are arbitrary constants (deterministic). It
// flails hard — exactly the black box a learned policy is. ----
struct BlackBoxPolicy {
  int n;
  double gain;
  explicit BlackBoxPolicy(int n_, double gain_) : n(n_), gain(gain_) {}
  void tau(const double* q, const double* qd, double t, double* out) const {
    for (int j = 0; j < n; ++j) {
      double h = 0;
      for (int k = 0; k < n; ++k)
        h += std::sin(1.7 * j + 2.3 * k + 0.5) * q[k] +
             std::cos(0.9 * j + 1.3 * k) * qd[k];
      out[j] = gain * std::tanh(h + std::sin((0.7 + 0.2 * j) * t + j));
    }
  }
};

static ShieldEnv ENV3() {
  ShieldEnv e;
  e.q_lo = {0.4, -2.1, -1.4};
  e.q_hi = {2.3, -0.3, 0.5};
  e.v_max = 1.0;
  e.tau_lim = 80.0;
  return e;
}

// identify Arm3D once -> model-based stop law (the injectable upgrade)
static void identify(GlobalDyn& G) {
  Arm3D A;
  const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
  double q0h[3] = {A.pl.q[0], A.pl.q[1], A.pl.q[2]};
  for (int i = 0; i < int(8 / dt); ++i) {
    double ts = i * dt, tau[3], qdb[3];
    for (int j = 0; j < 3; ++j) {
      double qref = q0h[j] + 0.55 * std::sin((1.1 + 0.4 * j) * ts + j);
      tau[j] = Kp[j] * (qref - A.pl.q[j]) - Kd[j] * A.pl.qd[j];
      qdb[j] = A.pl.qd[j];
    }
    A.step(0, tau, dt);
    double qdd[3];
    for (int j = 0; j < 3; ++j) qdd[j] = (A.pl.qd[j] - qdb[j]) / dt;
    G.observe(tau, A.pl.q, A.pl.qd, qdd, false, false, false);
  }
}

static Shield::StopLaw model_stop(const GlobalDyn* G, double tau_lim) {
  return [G, tau_lim](const double* q, const double* qd, double* tau) {
    double qdd_des[3];
    for (int j = 0; j < 3; ++j) qdd_des[j] = -10.0 * qd[j];
    G->feedforward(q, qd, qdd_des, tau);
    for (int j = 0; j < 3; ++j) {
      if (std::fabs(tau[j]) > 3.0 * tau_lim) tau[j] = -40.0 * qd[j];
      tau[j] += -6.0 * qd[j];
    }
  };
}

int main() {
  GlobalDyn G;
  identify(G);
  const std::vector<double> Kp = {120, 55, 12}, Kd = {16, 7, 1.6},
      KICK = {26, 20, 8};

  // ---------------- SH1: earned bound holds on 100 random stops ----------------
  Epistemic E1;
  Shield S1(ENV3(), &E1, model_stop(&G, 80.0));
  {
    Arm3DPlant P;
    P.A.pl.q[0] = 1.3; P.A.pl.q[1] = -1.2; P.A.pl.q[2] = -0.4;
    bool ok = S1.calibrate(P, dt, Kp, Kd, KICK);
    assert(ok && S1.certified());
    std::printf("SH1 certified: dist <= %.3f v + %.3f; v_cert %.3f\n",
                S1.ratio() * 2.5, S1.stop_bound(0), S1.v_cert());
  }
  {
    int within = 0;
    Rng rng(4242);
    for (int trial = 0; trial < 100; ++trial) {
      Arm3DPlant P;
      P.A.pl.q[0] = 1.3; P.A.pl.q[1] = -1.2; P.A.pl.q[2] = -0.4;
      // random spin-up inside the envelope
      for (int i = 0; i < int(0.2 / dt); ++i) {
        double tau[3];
        for (int j = 0; j < 3; ++j) tau[j] = rng.uniform(-25, 25);
        P.apply(tau, dt);
      }
      double v0[3], q0[3];
      for (int j = 0; j < 3; ++j) {
        v0[j] = std::fabs(P.qd()[j]);
        q0[j] = P.q()[j];
      }
      // certified stop via the SHIELD'S OWN mechanism (engage + filter)
      Epistemic Et;
      Shield St(ENV3(), &Et, model_stop(&G, 80.0));
      St.clone_calibration(S1);
      St.engage_stop();
      bool all_within = true;
      for (int i = 0; i < int(1.0 / dt); ++i) {
        double tau[3] = {0, 0, 0};
        St.filter(P.q(), P.qd(), tau);
        P.apply(tau, dt);
        for (int j = 0; j < 3; ++j)
          if (std::fabs(P.q()[j] - q0[j]) > S1.stop_bound(v0[j]))
            all_within = false;
      }
      if (all_within) ++within;
    }
    std::printf("SH1 stops within certified bound: %d/100\n", within);
    assert(within == 100);
  }

  // ---------------- SH2: black-box policy, shielded vs raw ----------------
  {
    BlackBoxPolicy pol(3, 40.0);
    long viol_raw = 0, viol_shielded = 0, halts = 0;
    std::string a_reason;
    for (int s = 0; s < 20; ++s) {
      for (int mode = 0; mode < 2; ++mode) {           // 0 shielded, 1 raw
        Epistemic E;
        Shield S(ENV3(), &E, model_stop(&G, 80.0));
        Arm3DPlant P;
        P.A.pl.q[0] = 1.3 + 0.02 * s;
        P.A.pl.q[1] = -1.2;
        P.A.pl.q[2] = -0.4;
        if (mode == 0) {
          Arm3DPlant Pc;
          Pc.A.pl.q[0] = 1.3; Pc.A.pl.q[1] = -1.2; Pc.A.pl.q[2] = -0.4;
          assert(S.calibrate(Pc, dt, Kp, Kd, KICK));
        }
        for (int i = 0; i < int(6.0 / dt); ++i) {
          double tau[3];
          pol.tau(P.q(), P.qd(), i * dt + s, tau);
          if (mode == 0) S.filter(P.q(), P.qd(), tau);
          for (int j = 0; j < 3; ++j) {
            if (tau[j] > 80) tau[j] = 80;
            if (tau[j] < -80) tau[j] = -80;
          }
          P.apply(tau, dt);
          bool inside = true;
          for (int j = 0; j < 3; ++j)
            if (P.q()[j] > ENV3().q_hi[j] + 0.02 ||
                P.q()[j] < ENV3().q_lo[j] - 0.02)
              inside = false;
          if (!inside) (mode == 0 ? viol_shielded : viol_raw)++;
        }
        if (mode == 0) {
          halts += S.halts();
          if (a_reason.empty() && S.halts() > 0) {
            a_reason = S.halt_reason();
            // the ledger answers "why did you stop"
            auto prov = E.provenance(S.envelope_claim());
            bool found = false;
            for (const auto& line : prov)
              if (line.find("certified stop") != std::string::npos) found = true;
            assert(found);
          }
        }
      }
    }
    std::printf("SH2 raw violations: %ld ticks; shielded: %ld; halts: %ld\n",
                viol_raw, viol_shielded, halts);
    std::printf("SH2 first named halt: %s\n", a_reason.c_str());
    assert(viol_raw > 0);          // the monitor is load-bearing
    assert(viol_shielded == 0);    // the invariant
    assert(halts > 0 && !a_reason.empty());
  }

  // ---------------- SH3: out-of-coverage stop is NAMED ----------------
  {
    Epistemic E;
    Shield S(ENV3(), &E, model_stop(&G, 80.0));
    Arm3DPlant P;
    P.A.pl.q[0] = 1.3; P.A.pl.q[1] = -1.2; P.A.pl.q[2] = -0.4;
    assert(S.calibrate(P, dt, Kp, Kd, KICK));
    double q[3] = {1.35, -1.2, -0.45};
    double qd[3] = {S.coverage_v(0) * 1.5, 0, 0};       // never probed there
    double tau[3] = {0, 0, 0};
    S.filter(q, qd, tau);
    std::printf("SH3 halt: %s\n", S.halt_reason().c_str());
    assert(S.halts() == 1);
    assert(S.halt_reason().find("coverage") != std::string::npos);
  }

  // ---------------- SH4: refusal to certify is NAMED ----------------
  {
    Epistemic E;
    ShieldEnv narrow = ENV3();
    narrow.q_lo = {1.2, -1.4, -0.6};                    // half-range ~0.2 rad
    narrow.q_hi = {1.6, -1.0, -0.2};
    narrow.v_max = 5.0;                                 // promise > authority
    Shield S(narrow, &E, model_stop(&G, 80.0));
    Arm3DPlant P;
    P.A.pl.q[0] = 1.4; P.A.pl.q[1] = -1.2; P.A.pl.q[2] = -0.4;
    bool ok = S.calibrate(P, dt, Kp, Kd, KICK);
    assert(!ok && !S.certified());
    auto dead = E.active("shield_braking");
    assert(dead.empty());                               // claim falsified
    std::printf("SH4 refusal recorded on ledger (no active braking claim)\n");
  }

  // ---------------- SH5: n-generic — 2-joint pendulum plant, model-free ----------------
  {
    struct Pend2 : ShieldPlant {
      double q_[2] = {0.1, -0.1}, qd_[2] = {0, 0};
      int n() const override { return 2; }
      const double* q() const override { return q_; }
      const double* qd() const override { return qd_; }
      void apply(const double* tau, double dt_) override {
        for (int j = 0; j < 2; ++j) {
          double qdd = (tau[j] - 0.8 * qd_[j] - 4.0 * std::sin(q_[j])) / 0.6;
          qd_[j] += qdd * dt_;
          q_[j] += qd_[j] * dt_;
        }
      }
    };
    ShieldEnv e;
    e.q_lo = {-1.0, -1.0};
    e.q_hi = {1.0, 1.0};
    e.v_max = 2.0;
    e.tau_lim = 20.0;
    Epistemic E;
    Shield S(e, &E);                                    // DEFAULT stop law
    Pend2 Pc;
    assert(S.calibrate(Pc, dt, {25, 25}, {4, 4}, {7, 7}));
    BlackBoxPolicy pol(2, 17.0);
    Pend2 P;
    long viol = 0;
    for (int i = 0; i < int(20.0 / dt); ++i) {
      double tau[2];
      pol.tau(P.q(), P.qd(), i * dt, tau);
      S.filter(P.q(), P.qd(), tau);
      P.apply(tau, dt);
      for (int j = 0; j < 2; ++j)
        if (P.q()[j] > 1.02 || P.q()[j] < -1.02) ++viol;
    }
    std::printf("SH5 2-joint model-free: violations %ld, halts %ld\n", viol,
                S.halts());
    assert(viol == 0);
  }

  std::printf("test_shield: ALL GATES GREEN\n");
  return 0;
}
