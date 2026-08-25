// 3D-arm core + GLOBAL learning gate (the mathematical fix for "why doesn't it
// learn once and stay learned"): torque-space identification tau = Y(q,qd,qdd)·Θ
// with CONSTANT physical parameters. Gates:
//  G1 spatial dynamics sanity (yaw block, centrifugal coupling into pitch)
//  G2 ONE babble episode -> model valid across the ENTIRE workspace (random-state
//     sweep), and a work period with ZERO covariance resets (vs the old local
//     model that reset on every posture change)
//  G3 payload attach -> at most 2 resets, then global validity again + the
//     payload MASS is readable from the parameter vector
//  G4 arena gravity change -> inside the model class: <=2 resets, global again
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm3d.h"

using namespace usk;
const double dt = 0.002;

static double gsweep_err(Arm3D& A, GlobalDyn& G, Rng& rng, int n = 200) {
  // validation sweep: does Y·Θ predict the torque the PLANT actually needs,
  // at random states all over the workspace?
  int ok = 0;
  for (int s = 0; s < n; ++s) {
    double q[3] = {rng.uniform(0.3, 2.4), rng.uniform(-2.2, -0.3), rng.uniform(-1.5, 0.5)};
    double qd[3] = {rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)};
    double qdd[3] = {rng.uniform(-8, 8), rng.uniform(-8, 8), rng.uniform(-8, 8)};
    double treq[3];
    A.pl.rne(q, qd, qdd, A.pl.field, treq);
    for (int r = 0; r < 3; ++r)
      treq[r] = (treq[r] + A.pl.fric * qd[r]) / A.pl.gain[r];
    double Y[3][GlobalDyn::P], pred[3];
    G.regressor(q, qd, qdd, Y);
    double num = 0, den = 0;
    for (int r = 0; r < 3; ++r) {
      pred[r] = 0;
      for (int i = 0; i < GlobalDyn::P; ++i) pred[r] += G.th[r][i] * Y[r][i];
      num += (pred[r] - treq[r]) * (pred[r] - treq[r]);
      den += treq[r] * treq[r];
    }
    if (std::sqrt(num) / (std::sqrt(den) + 3.0) < 0.08) ++ok;
  }
  return double(ok) / n;
}

// work period: track sinusoidal joint references using the GLOBAL feedforward
static void work(Arm3D& A, GlobalDyn& G, double seconds, double* tstart) {
  double iw[3] = {0, 0, 0};
  for (int i = 0; i < int(seconds / dt); ++i) {
    double ts = *tstart + i * dt;
    double q0d[3], qd_des[3];
    for (int j = 0; j < 3; ++j) {
      q0d[j] = (j == 0 ? 1.5 : j == 1 ? -1.2 : -0.5) + 0.6 * std::sin((0.7 + 0.3 * j) * ts + j);
      qd_des[j] = 0.6 * (0.7 + 0.3 * j) * std::cos((0.7 + 0.3 * j) * ts + j)
                + 2.0 * (q0d[j] - A.pl.q[j]);
    }
    double qdd_des[3], tau[3], qdb[3];
    for (int j = 0; j < 3; ++j) qdd_des[j] = 8.0 * (qd_des[j] - A.pl.qd[j]);
    G.feedforward(A.pl.q, A.pl.qd, qdd_des, tau);
    for (int j = 0; j < 3; ++j) {
      iw[j] = std::fmax(-30.0, std::fmin(30.0, iw[j] + 12.0 * (qd_des[j] - A.pl.qd[j]) * dt));
      tau[j] += 2.0 * (qd_des[j] - A.pl.qd[j]) + iw[j];
      qdb[j] = A.pl.qd[j];
    }
    double mx = std::fmax(std::fabs(tau[0]), std::fmax(std::fabs(tau[1]), std::fabs(tau[2])));
    bool sat = mx > 80;
    if (sat) for (int j = 0; j < 3; ++j) tau[j] *= 80 / mx;
    // slow yaw sweep so the horizontal-gravity mixing stays quasi-static
    double tau0 = 4.0 * (0.4 * std::sin(0.15 * ts) - A.q0) - 3.0 * A.qd0;
    A.step(tau0, tau, dt);
    double qdd_m[3];
    for (int j = 0; j < 3; ++j) qdd_m[j] = (A.pl.qd[j] - qdb[j]) / dt;
    G.observe(tau, A.pl.q, A.pl.qd, qdd_m, sat, std::fabs(A.qd0) > 1.0, A.pl.payload > 0);
  }
  *tstart += seconds;
}

int main() {
  Rng rng(2026);

  // ---------------- G1: spatial dynamics sanity ----------------
  {
    Arm3D A;
    A.pl.q[0] = 0.3; A.pl.q[1] = -0.2; A.pl.q[2] = 0.0;   // extended posture
    double I = A.yaw_inertia();
    double z[3] = {0, 0, 0};
    double qd0_before = A.qd0;
    A.step(10.0, z, dt);
    double qdd0 = (A.qd0 - qd0_before) / dt;
    std::printf("G1: I_yaw %.3f, yaw accel %.2f (expected ~%.2f)\n", I, qdd0, 10.0 / I);
    assert(std::fabs(qdd0 - 10.0 / I) / (10.0 / I) < 0.15);
    // centrifugal coupling: spinning must push the (free) pitch chain outward
    Arm3D B, C;
    for (Arm3D* X : {&B, &C}) { X->pl.q[0] = 1.2; X->pl.q[1] = -0.5; X->pl.q[2] = -0.3; }
    B.qd0 = 4.0;
    double zb[3] = {0, 0, 0};
    for (int i = 0; i < 100; ++i) { B.step(0, zb, dt); C.step(0, zb, dt); }
    double dq = std::fabs(B.pl.q[1] - C.pl.q[1]) + std::fabs(B.pl.q[0] - C.pl.q[0]);
    std::printf("G1: centrifugal pitch deflection %.4f rad\n", dq);
    assert(dq > 0.01);
  }

  // ---------------- G2: one babble => GLOBAL validity, zero-reset work ----------------
  Arm3D A;
  GlobalDyn G;
  double tclock = 0;
  {
    // babbling with a PD hold (same recipe the calibration gate validated)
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
      double qdd_m[3];
      for (int j = 0; j < 3; ++j) qdd_m[j] = (A.pl.qd[j] - qdb[j]) / dt;
      G.observe(tau, A.pl.q, A.pl.qd, qdd_m, false, false, false);
    }
    tclock = 8;
    double frac = gsweep_err(A, G, rng);
    int r0 = G.resets;
    work(A, G, 20, &tclock);
    std::printf("G2: global sweep %.0f%% valid after ONE babble; work resets %d\n",
                frac * 100, G.resets - r0);
    assert(frac > 0.9);            // learned once, valid over the whole workspace
    assert(G.resets - r0 == 0);    // NO re-learning during ordinary work
  }

  // ---------------- G3: payload attach => one jump, then global again ----------------
  {
    // individual raw parameters are NOT identifiable (columns are correlated;
    // only base combinations are) — so the mass readout must be FUNCTIONAL:
    // the change in predicted static holding torque divided by the lever arm.
    GlobalDyn G_pre = G;
    int r0 = G.resets;
    A.pl.payload = 2.0;
    work(A, G, 6, &tclock);
    int dr = G.resets - r0;
    double frac = gsweep_err(A, G, rng);
    double qs[3] = {1.2, -0.9, -0.4}, z3[3] = {0, 0, 0}, t_now[3], t_pre[3];
    G.feedforward(qs, z3, z3, t_now);
    G_pre.feedforward(qs, z3, z3, t_pre);
    PlanarArm tmp; Vec2 pp[4]; double ph[3];
    for (int i = 0; i < 3; ++i) tmp.q[i] = qs[i];
    tmp.fk(qs, pp, ph);
    double lever = std::fabs(pp[3].x - tmp.base.x);
    double m_est = std::fabs(t_now[0] - t_pre[0]) / (A.gmag * lever);
    std::printf("G3: payload resets %d, sweep %.0f%%, functional mass est %.2f (true 2.0)\n",
                dr, frac * 100, m_est);
    assert(dr <= 2);
    assert(frac > 0.9);
    assert(std::fabs(m_est - 2.0) < 0.4);
  }

  // ---------------- G4: arena gravity change is INSIDE the model class ----------------
  {
    int r0 = G.resets;
    A.gmag = 5.5;                  // ~Mars-and-a-half
    work(A, G, 12, &tclock);       // an EXTERNAL change is a full re-identification;
    int dr = G.resets - r0;        // convergence needs a little more excitation
    double frac = gsweep_err(A, G, rng);
    std::printf("G4: gravity-change resets %d, sweep %.0f%%\n", dr, frac * 100);
    assert(dr <= 2);
    assert(frac > 0.88);
  }

  std::puts("test_arm3d: OK");
  return 0;
}
