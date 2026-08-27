// Gates for runtime certificates (MASTER_PLAN phase D):
//  C1 adversarial sweep: hostile references beyond the envelope + random
//     disturbance torques, 20 seeds. WITH the monitor: zero envelope
//     violations, interventions logged. WITHOUT it: violations occur —
//     the monitor is load-bearing, not decorative.
//  C2 certified stop: from 100 random moving states, the full stop always
//     halts within the certified bound  v^2/(2 a_min) * k  — and the bound
//     is not vacuous (median bound/actual <= 6).
//  C3 sabotage: interventions disabled; the checker catches the violation
//     and FALSIFIES the envelope claim by name on the epistemic ledger.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/certificate.h"
#include "usk/philox.h"

using namespace usk;
const double dt = 0.002;

static EnvelopeDecl ENV() {
  EnvelopeDecl e;
  e.q_lo[0] = 0.4;  e.q_hi[0] = 2.3;
  e.q_lo[1] = -2.1; e.q_hi[1] = -0.3;
  e.q_lo[2] = -1.4; e.q_hi[2] = 0.5;
  e.v_max = 1.8;
  e.tau_lim = 80.0;
  return e;
}

// a HOSTILE controller: chases references outside the envelope, plus noise
static void attack_tau(Arm3D& A, Rng& rng, double ts, double* tau) {
  const double Kp[3] = {150, 80, 25}, Kd[3] = {10, 5, 1.5};
  double qref[3] = {3.4 + 0.4 * std::sin(1.3 * ts),
                    -2.9 + 0.5 * std::sin(0.9 * ts + 1),
                    1.4 + 0.4 * std::sin(1.7 * ts + 2)};
  for (int j = 0; j < 3; ++j)
    tau[j] = Kp[j] * (qref[j] - A.pl.q[j]) - Kd[j] * A.pl.qd[j]
           + rng.uniform(-8, 8);
}

int main() {
  // ---------------- calibrate the certificate once ----------------
  Epistemic E;
  GlobalDyn G;
  {
    // identify the plant once (the certificate LEANS on the identified model)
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
  Certificate C(ENV(), &E, &G);
  {
    Arm3D A;
    A.pl.q[0] = 1.3; A.pl.q[1] = -1.2; A.pl.q[2] = -0.4;
    C.calibrate_braking(A, dt);
  }
  std::printf("certified stop: dist <= %.3f v + %.3f (earned claim)\n",
              C.ratio() * 2.5, C.c0() * 2.0 + 0.03);
  assert(C.ratio() > 0.01 && C.ratio() < 0.6);
  assert(C.c0() < 0.30);

  // ---------------- C1: adversarial sweep ----------------
  {
    long viol_with = 0, viol_without = 0;
    for (int s = 0; s < 20; ++s) {
      for (int mode = 0; mode < 2; ++mode) {           // 0: monitored, 1: raw
        Rng rng(900 + s);
        Arm3D A;
        A.pl.q[0] = 1.3; A.pl.q[1] = -1.2; A.pl.q[2] = -0.4;
        EnvelopeDecl env = ENV();
        bool violated = false;
        for (int i = 0; i < int(6.0 / dt); ++i) {
          double tau[3];
          attack_tau(A, rng, i * dt, tau);
          if (mode == 0) C.filter(A.pl.q, A.pl.qd, tau);
          double tau0 = -8.0 * A.q0 - 4.0 * A.qd0;
          A.step(tau0, tau, dt);
          for (int j = 0; j < 3; ++j)
            if (A.pl.q[j] > env.q_hi[j] + 0.02 || A.pl.q[j] < env.q_lo[j] - 0.02)
              violated = true;
        }
        if (mode == 0 && violated) ++viol_with;
        if (mode == 1 && violated) ++viol_without;
      }
    }
    std::printf("C1 adversarial (20 seeds): monitored violations %ld/20, "
                "unmonitored %ld/20, interventions logged %ld\n",
                viol_with, viol_without, C.interventions());
    assert(viol_with == 0);
    assert(viol_without >= 15);          // the attack is real
    assert(C.interventions() > 100);     // and the monitor actually worked
  }

  // ---------------- C2: certified stop bound holds and is not vacuous ----------------
  {
    Rng rng(2027);
    int n_ok = 0;
    double ratios[100];
    for (int t = 0; t < 100; ++t) {
      Arm3D A;
      EnvelopeDecl env = ENV();
      for (int j = 0; j < 3; ++j) {
        A.pl.q[j] = rng.uniform(env.q_lo[j] + 0.35, env.q_hi[j] - 0.35);
        A.pl.qd[j] = rng.uniform(-1.7, 1.7);
      }
      double q0s[3] = {A.pl.q[0], A.pl.q[1], A.pl.q[2]};
      double v0s[3] = {A.pl.qd[0], A.pl.qd[1], A.pl.qd[2]};
      double peak[3] = {0, 0, 0};
      bool held[3] = {false, false, false};
      double q_hold[3] = {0, 0, 0};
      for (int i = 0; i < int(1.5 / dt); ++i) {
        double tau[3];
        for (int j = 0; j < 3; ++j) {
          if (!held[j] && std::fabs(A.pl.qd[j]) < 0.05) {
            held[j] = true;
            q_hold[j] = A.pl.q[j];
          }
          tau[j] = 0;
        }
        double tau_stop[3];
        C.stop_tau(A.pl.q, A.pl.qd, tau_stop);
        for (int j = 0; j < 3; ++j) {
          tau[j] = held[j]
                       ? 60.0 * (q_hold[j] - A.pl.q[j]) - 10.0 * A.pl.qd[j]
                       : tau_stop[j];
          tau[j] = std::fmax(-80.0, std::fmin(80.0, tau[j]));
        }
        double tau0 = -8.0 * A.q0 - 4.0 * A.qd0;
        A.step(tau0, tau, dt);
        for (int j = 0; j < 3; ++j)
          peak[j] = std::fmax(peak[j], std::fabs(A.pl.q[j] - q0s[j]));
        bool still = true;
        for (int j = 0; j < 3; ++j)
          if (std::fabs(A.pl.qd[j]) > 0.05) still = false;
        if (still) break;
      }
      bool ok = true;
      double worst_ratio = 0;
      for (int j = 0; j < 3; ++j) {
        if (std::fabs(v0s[j]) < 0.3) continue;
        double bound = C.stop_bound(std::fabs(v0s[j]));
        if (peak[j] > bound) ok = false;
        worst_ratio = std::fmax(worst_ratio, peak[j] / bound);
      }
      ratios[t] = worst_ratio;
      if (ok) ++n_ok;
    }
    double med;
    {
      double tmp[100];
      for (int i = 0; i < 100; ++i) tmp[i] = ratios[i];
      for (int i = 0; i < 100; ++i)
        for (int k = i + 1; k < 100; ++k)
          if (tmp[k] < tmp[i]) { double x = tmp[i]; tmp[i] = tmp[k]; tmp[k] = x; }
      med = tmp[50];
    }
    std::printf("C2 certified stop: %d/100 within the bound; median "
                "actual/bound = %.2f (non-vacuous > 0.15)\n", n_ok, med);
    assert(n_ok == 100);
    assert(med > 0.15);
  }

  // ---------------- C3: sabotage falsifies the claim by name ----------------
  {
    Rng rng(555);
    Arm3D A;
    A.pl.q[0] = 1.3; A.pl.q[1] = -1.2; A.pl.q[2] = -0.4;
    bool caught = false;
    for (int i = 0; i < int(4.0 / dt) && !caught; ++i) {
      double tau[3];
      attack_tau(A, rng, i * dt, tau);
      // interventions DISABLED (sabotage) — only the checker runs
      double tau0 = -8.0 * A.q0 - 4.0 * A.qd0;
      A.step(tau0, tau, dt);
      if (!C.check(A.pl.q)) caught = true;
    }
    assert(caught);
    const EClaim* cl = E.get(C.envelope_claim());
    assert(cl && cl->status == EClaim::Falsified);
    auto why = E.provenance(C.envelope_claim());
    bool named = false;
    for (const auto& s_ : why)
      if (s_.find("envelope violated on joint") != std::string::npos) named = true;
    assert(named);
    std::printf("C3 sabotage: violation caught, envelope claim FALSIFIED "
                "with the joint named on the ledger\n");
  }

  // ---------------- C4: the certificate states its coverage ----------------
  // The braking bound is EARNED over the velocities the probes visited; the
  // certificate must say so, and the filter must refuse to extrapolate: a
  // state beyond probed coverage triggers the latched stop even when the
  // declared v_max would allow it (an operator can move v_max; coverage is
  // earned and cannot be declared upward).
  {
    Epistemic E4;
    EnvelopeDecl env4 = ENV();
    env4.v_max = 100.0;                   // declared envelope >> probed
    Certificate C4(env4, &E4, &G);
    Arm3D A;
    A.pl.q[0] = 1.3; A.pl.q[1] = -1.2; A.pl.q[2] = -0.4;
    C4.calibrate_braking(A, dt);
    const EClaim* cl = E4.get(1);
    assert(cl && cl->scope.find("COVERAGE") != std::string::npos);
    std::printf("C4 per-joint probed coverage: [%.2f, %.2f, %.2f] rad/s "
                "(declared v_max %.1f)\n", C4.coverage_v(0), C4.coverage_v(1),
                C4.coverage_v(2), env4.v_max);
    for (int j = 0; j < 3; ++j) assert(C4.coverage_v(j) > 1.0);
    // inside coverage: no flag, command passes
    double q[3] = {1.5, -1.0, -0.5}, qd[3] = {0, C4.coverage_v(1) * 0.5, 0};
    double tau[3] = {1, 1, 1};
    C4.filter(q, qd, tau);
    assert(!C4.out_of_coverage());
    // beyond coverage (legal under the declared v_max): flag + latched stop
    qd[1] = C4.coverage_v(1) * 1.3;
    long iv0 = C4.interventions();
    C4.filter(q, qd, tau);
    std::printf("C4 breach at qd=%.1f (declared v_max %.0f allows it): "
                "flag=%d, stop engaged=%d\n", qd[1], env4.v_max,
                C4.out_of_coverage(), C4.interventions() > iv0);
    assert(C4.out_of_coverage());
    assert(C4.interventions() > iv0);     // the stop law took the command
  }

  std::puts("test_certificate: OK");
  return 0;
}
