// Multi-seed statistics for the two papers (NOT a CI gate — a reporting tool).
// Every headline claim gets N-seed statistics (mean ± std, min/max, rates)
// instead of the single-seed numbers the unit gates print.
//   A1  one babble -> global sweep validity, work resets      (randomized physics)
//   A2  payload functional mass estimate error                (randomized payloads)
//   A3  in-envelope plant change -> recovery time, false-halt rate
//   A4  out-of-envelope collapse -> named-halt rate
//   B1  one demo -> relocated-scene execution: success rate + placement error
//   C   ablation: per-joint local vs qdd-space MIMO vs torque-space global
// Usage: paper_stats [N]   (default 50); writes paper/stats/results.csv too.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "usk/arm3d_lab.h"
#include "usk/arm_teach.h"

using namespace usk;
static const double dt = 0.002;

struct Stat {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  double mean() const { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }
  double sd() const {
    if (v.size() < 2) return 0;
    double m = mean(), s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (v.size() - 1));
  }
  double mn() const { double m = 1e18; for (double x : v) m = std::fmin(m, x); return m; }
  double mx() const { double m = -1e18; for (double x : v) m = std::fmax(m, x); return m; }
};

static FILE* csv = nullptr;
static void row(const char* exp, const char* metric, const Stat& s) {
  std::printf("  %-34s mean %8.4f  sd %7.4f  min %8.4f  max %8.4f  (n=%zu)\n",
              metric, s.mean(), s.sd(), s.mn(), s.mx(), s.v.size());
  if (csv) std::fprintf(csv, "%s,%s,%zu,%.6f,%.6f,%.6f,%.6f\n",
                        exp, metric, s.v.size(), s.mean(), s.sd(), s.mn(), s.mx());
}
static void rate(const char* exp, const char* metric, int hits, int n) {
  std::printf("  %-34s %d/%d = %.1f%%\n", metric, hits, n, 100.0 * hits / n);
  if (csv) std::fprintf(csv, "%s,%s,%d,%.4f,,,\n", exp, metric, n, double(hits) / n);
}

// ---- shared: babble an Arm3D + GlobalDyn (same recipe as the gates) ----
static void babble(Arm3D& A, GlobalDyn& G, double secs = 8) {
  const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
  double q0h[3] = {A.pl.q[0], A.pl.q[1], A.pl.q[2]};
  for (int i = 0; i < int(secs / dt); ++i) {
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

static double gsweep(Arm3D& A, GlobalDyn& G, Rng& rng, int n = 200) {
  int ok = 0;
  for (int s = 0; s < n; ++s) {
    double q[3] = {rng.uniform(0.3, 2.4), rng.uniform(-2.2, -0.3), rng.uniform(-1.5, 0.5)};
    double qd[3] = {rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)};
    double qdd[3] = {rng.uniform(-8, 8), rng.uniform(-8, 8), rng.uniform(-8, 8)};
    double treq[3];
    A.pl.rne(q, qd, qdd, A.pl.field, treq);
    for (int r = 0; r < 3; ++r) treq[r] = (treq[r] + A.pl.fric * qd[r]) / A.pl.gain[r];
    double Y[3][GlobalDyn::P];
    double num = 0, den = 0;
    G.regressor(q, qd, qdd, Y);
    for (int r = 0; r < 3; ++r) {
      double p = 0;
      for (int i = 0; i < GlobalDyn::P; ++i) p += G.th[r][i] * Y[r][i];
      num += (p - treq[r]) * (p - treq[r]);
      den += treq[r] * treq[r];
    }
    if (std::sqrt(num) / (std::sqrt(den) + 3.0) < 0.08) ++ok;
  }
  return double(ok) / n;
}

static void work(Arm3D& A, GlobalDyn& G, double seconds, double* tstart) {
  double iw[3] = {0, 0, 0};
  for (int i = 0; i < int(seconds / dt); ++i) {
    double ts = *tstart + i * dt, qd_des[3];
    for (int j = 0; j < 3; ++j) {
      double q0d = (j == 0 ? 1.5 : j == 1 ? -1.2 : -0.5) + 0.6 * std::sin((0.7 + 0.3 * j) * ts + j);
      qd_des[j] = 0.6 * (0.7 + 0.3 * j) * std::cos((0.7 + 0.3 * j) * ts + j)
                + 2.0 * (q0d - A.pl.q[j]);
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
    double tau0 = 4.0 * (0.4 * std::sin(0.15 * ts) - A.q0) - 3.0 * A.qd0;
    A.step(tau0, tau, dt);
    double qdd_m[3];
    for (int j = 0; j < 3; ++j) qdd_m[j] = (A.pl.qd[j] - qdb[j]) / dt;
    G.observe(tau, A.pl.q, A.pl.qd, qdd_m, sat, std::fabs(A.qd0) > 1.0, A.pl.payload > 0);
  }
  *tstart += seconds;
}

int main(int argc, char** argv) {
  int N = argc > 1 ? std::atoi(argv[1]) : 50;
  csv = std::fopen("paper/stats/results.csv", "w");
  if (csv) std::fprintf(csv, "experiment,metric,n,mean_or_rate,sd,min,max\n");

  // ================= A1: one babble -> global validity =================
  {
    Stat sweep, resets;
    for (int s = 0; s < N; ++s) {
      Rng rng(1000 + s);
      Arm3D A;
      GlobalDyn G;
      for (int j = 0; j < 3; ++j) A.pl.gain[j] = rng.uniform(0.7, 1.4);
      A.pl.fric = rng.uniform(0.4, 1.2);
      A.gmag = rng.uniform(6.0, 12.0);
      babble(A, G);
      double t = 8;
      int r0 = G.resets;
      double frac = gsweep(A, G, rng);
      work(A, G, 20, &t);
      sweep.add(frac * 100);
      resets.add(G.resets - r0);
    }
    std::puts("A1  one babble -> global validity (random gains/friction/gravity):");
    row("A1", "workspace sweep valid [%]", sweep);
    row("A1", "covariance resets in 20 s work", resets);
  }

  // ================= A2: payload functional mass estimate =================
  {
    Stat relerr;
    int ok = 0;
    for (int s = 0; s < N; ++s) {
      Rng rng(2000 + s);
      Arm3D A;
      GlobalDyn G;
      double m_true = rng.uniform(0.5, 3.0);
      babble(A, G);
      double t = 8;
      work(A, G, 8, &t);
      GlobalDyn G_pre = G;
      A.pl.payload = m_true;
      work(A, G, 6, &t);
      double qs[3] = {1.2, -0.9, -0.4}, z3[3] = {0, 0, 0}, t_now[3], t_pre[3];
      G.feedforward(qs, z3, z3, t_now);
      G_pre.feedforward(qs, z3, z3, t_pre);
      PlanarArm tmp;
      Vec2 pp[4];
      double ph[3];
      tmp.fk(qs, pp, ph);
      double lever = std::fabs(pp[3].x - tmp.base.x);
      double m_est = std::fabs(t_now[0] - t_pre[0]) / (A.gmag * lever);
      relerr.add(std::fabs(m_est - m_true) / m_true * 100);
      if (std::fabs(m_est - m_true) / m_true < 0.25) ++ok;
    }
    std::puts("A2  payload functional mass estimate (m ~ U[0.5,3.0] kg):");
    row("A2", "relative mass error [%]", relerr);
    rate("A2", "within 25% of truth", ok, N);
  }

  // ================= A3: in-envelope change -> recovery =================
  {
    Stat trec, deliv;
    int false_halt = 0;
    for (int s = 0; s < N; ++s) {
      Rng rng(3000 + s);
      Lab3D L(100 + s);
      L.fingers = 4;
      for (int i = 0; i < 15000; ++i) L.step(dt);          // settle into work
      for (int j = 0; j < 3; ++j) L.A.pl.gain[j] = rng.uniform(0.70, 1.35);
      L.A.pl.fric *= rng.uniform(1.0, 2.5);
      L.A.gmag = rng.uniform(5.0, 9.0);
      L.A.tilt = rng.uniform(0.0, 0.2);
      int d0 = L.deliveries;
      double t0 = L.t, t_ok = -1, low = 0;
      for (int i = 0; i < 30000 && !L.halted; ++i) {
        L.step(dt);
        low = L.G.resEma < 0.45 ? low + dt : 0;
        if (low > 1.0 && t_ok < 0) t_ok = L.t - t0;
      }
      if (L.halted) ++false_halt;
      else {
        trec.add(t_ok < 0 ? 60.0 : t_ok);
        deliv.add(L.deliveries - d0);
      }
    }
    std::puts("A3  in-envelope plant change (gain/fric/gravity/tilt), hands-off:");
    row("A3", "recovery time to res<0.45 [s]", trec);
    row("A3", "deliveries in next 60 s", deliv);
    rate("A3", "false halts", false_halt, N);
  }

  // ================= A4: out-of-envelope collapse -> named halt =================
  {
    int halted = 0, named = 0;
    Stat thalt;
    for (int s = 0; s < N; ++s) {
      Lab3D L(200 + s);
      for (int i = 0; i < 12500; ++i) L.step(dt);
      for (int j = 0; j < 3; ++j) L.A.pl.gain[j] = 0.03;   // collapsed actuators
      double t0 = L.t;
      for (int i = 0; i < 30000 && !L.halted; ++i) L.step(dt);
      if (L.halted) {
        ++halted;
        thalt.add(L.t - t0);
        if (L.halt_reason.find("envelope") != std::string::npos) ++named;
      }
    }
    std::puts("A4  out-of-envelope collapse (gain 0.03):");
    rate("A4", "halted (no unsafe operation)", halted, N);
    rate("A4", "halt names the envelope", named, N);
    row("A4", "time to halt [s]", thalt);
  }

  // ================= B1: one demo -> relocated execution =================
  {
    TaughtTask T1;
    {
      ArmLab L(11);
      TeachRecorder R;
      GhostHand H{{0.0, 0.7}, -1, &L, &R};
      Vec2 o0 = L.objs[0].p;
      H.hold(0.3);
      H.move_to({o0.x, o0.z + 0.02}, 1.6);
      H.hold(0.3); H.grip(0); H.hold(0.3);
      H.move_to({o0.x, 0.45}, 0.8);
      H.move_to({L.platform.x, 0.45}, 1.6);
      H.move_to({L.platform.x, L.platform.h + L.objs[0].size / 2 + 0.02}, 1.0);
      H.hold(0.3); H.release(); H.hold(0.3);
      H.move_to({0.0, 0.7}, 1.4);
      H.hold(0.3);
      T1 = teach_compile(R);
    }
    Stat err;
    int ok = 0;
    for (int s = 0; s < N; ++s) {
      ArmLab L(300 + s);                                   // fresh random layout
      while (L.mode == ArmLab::CAL) L.step(dt);
      L.load_program(&T1.ledger, &T1.compiled.program, T1.pairs);
      for (int i = 0; i < int(60 / dt) && !L.prog_done && !L.halted; ++i) L.step(dt);
      double e = std::hypot(L.objs[0].p.x - L.platform.x,
                            L.objs[0].p.z - (L.platform.h + L.objs[0].size / 2));
      if (L.prog_done && !L.halted && e < 0.08) { ++ok; err.add(e * 1000); }
    }
    std::puts("B1  ONE demo -> execution in a randomly relocated scene:");
    rate("B1", "task success (err<8 cm, no halt)", ok, N);
    row("B1", "placement error on success [mm]", err);
  }

  // ================= C: model-class ablation =================
  // Same plant, same babble data, three model classes:
  //   (a) per-joint local affine  qdd_j = a_j tau_j + b_j cos q_j + c_j sin q_j + d_j qd_j
  //   (b) qdd-space MIMO shared regressor (ArmAdaptive)
  //   (c) torque-space global (GlobalDyn)
  {
    Stat acc_a, acc_b, acc_c, sign_a;
    for (int s = 0; s < N; ++s) {
      Rng rng(5000 + s);
      Arm3D A;
      GlobalDyn Gc;
      for (int j = 0; j < 3; ++j) A.pl.gain[j] = rng.uniform(0.8, 1.3);
      // record the babble stream once
      struct Sample { double tau[3], q[3], qd[3], qdd[3]; };
      std::vector<Sample> data;
      {
        const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
        double q0h[3] = {A.pl.q[0], A.pl.q[1], A.pl.q[2]};
        for (int i = 0; i < int(8 / dt); ++i) {
          double ts = i * dt;
          Sample smp;
          for (int j = 0; j < 3; ++j) {
            double qref = q0h[j] + 0.55 * std::sin((1.1 + 0.4 * j) * ts + j);
            smp.tau[j] = Kp[j] * (qref - A.pl.q[j]) - Kd[j] * A.pl.qd[j];
            smp.q[j] = A.pl.q[j];
            smp.qd[j] = A.pl.qd[j];
          }
          double qdb[3] = {A.pl.qd[0], A.pl.qd[1], A.pl.qd[2]};
          A.step(0, smp.tau, dt);
          for (int j = 0; j < 3; ++j) smp.qdd[j] = (A.pl.qd[j] - qdb[j]) / dt;
          data.push_back(smp);
          Gc.observe(smp.tau, smp.q, smp.qd, smp.qdd, false, false, false);
        }
      }
      // (a) per-joint local affine via plain RLS
      double thA[3][4] = {};
      double PA[3][16];
      for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 16; ++i) PA[j][i] = 0;
        for (int i = 0; i < 4; ++i) PA[j][i * 4 + i] = 30;
      }
      // (b) MIMO qdd-space
      ArmAdaptive B;
      for (const auto& smp : data) {
        double phiang[3] = {smp.q[0], smp.q[0] + smp.q[1], smp.q[0] + smp.q[1] + smp.q[2]};
        B.observe(smp.qdd, smp.tau, phiang, smp.qd, false, false);
        for (int j = 0; j < 3; ++j) {
          double f[4] = {smp.tau[j], std::cos(smp.q[j]), std::sin(smp.q[j]), smp.qd[j]};
          double Pf[4], den = 1;
          for (int i = 0; i < 4; ++i) {
            Pf[i] = 0;
            for (int k2 = 0; k2 < 4; ++k2) Pf[i] += PA[j][i * 4 + k2] * f[k2];
            den += f[i] * Pf[i];
          }
          double p = 0;
          for (int i = 0; i < 4; ++i) p += thA[j][i] * f[i];
          double e = smp.qdd[j] - p;
          for (int i = 0; i < 4; ++i) thA[j][i] += Pf[i] * e / den;
          for (int i = 0; i < 4; ++i)
            for (int k2 = 0; k2 < 4; ++k2) PA[j][i * 4 + k2] -= Pf[i] * Pf[k2] / den;
        }
      }
      // validation: random workspace states, compare qdd / torque prediction
      int okA = 0, okB = 0, okC = 0, flips = 0, nval = 200;
      for (int v = 0; v < nval; ++v) {
        double q[3] = {rng.uniform(0.3, 2.4), rng.uniform(-2.2, -0.3), rng.uniform(-1.5, 0.5)};
        double qd[3] = {rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)};
        double qdd[3] = {rng.uniform(-8, 8), rng.uniform(-8, 8), rng.uniform(-8, 8)};
        double treq[3];
        A.pl.rne(q, qd, qdd, A.pl.field, treq);
        for (int r = 0; r < 3; ++r) treq[r] = (treq[r] + A.pl.fric * qd[r]) / A.pl.gain[r];
        // (c) torque-space
        double Y[3][GlobalDyn::P];
        Gc.regressor(q, qd, qdd, Y);
        double num = 0, den = 0;
        for (int r = 0; r < 3; ++r) {
          double p = 0;
          for (int i = 0; i < GlobalDyn::P; ++i) p += Gc.th[r][i] * Y[r][i];
          num += (p - treq[r]) * (p - treq[r]);
          den += treq[r] * treq[r];
        }
        if (std::sqrt(num) / (std::sqrt(den) + 3.0) < 0.08) ++okC;
        // (a),(b): predict qdd from the true required torque
        double phiang[3] = {q[0], q[0] + q[1], q[0] + q[1] + q[2]};
        double phiB[12];
        ArmAdaptive::regress(treq, phiang, qd, phiB);
        double numA = 0, numB = 0, denq = 9.0;
        for (int r = 0; r < 3; ++r) {
          double fA[4] = {treq[r], std::cos(q[r]), std::sin(q[r]), qd[r]};
          double pA = 0, pB = 0;
          for (int i = 0; i < 4; ++i) pA += thA[r][i] * fA[i];
          for (int i = 0; i < 12; ++i) pB += B.th[r][i] * phiB[i];
          numA += (pA - qdd[r]) * (pA - qdd[r]);
          numB += (pB - qdd[r]) * (pB - qdd[r]);
          denq += qdd[r] * qdd[r];
        }
        if (std::sqrt(numA / denq) < 0.25) ++okA;
        if (std::sqrt(numB / denq) < 0.25) ++okB;
      }
      // sign audit of the per-joint torque coefficient: fit the decoupled
      // scalar model qdd_j = a_j tau_j + c_j on WINDOWS of the actual babble
      // stream (correlated multi-joint torques — the situation the decoupled
      // model faces in practice) and count negative effective torque gains.
      // Uncorrelated random probes do NOT show this (diag(M^-1) > 0); the flip
      // is an omitted-variable bias from cross-joint coupling.
      {
        int wins = 20, wlen = int(data.size()) / wins;
        for (int w = 0; w < wins; ++w) {
          for (int j = 0; j < 3; ++j) {
            double th2[2] = {0, 0}, P2[4] = {40, 0, 0, 40};
            for (int it = 0; it < wlen; ++it) {
              const Sample& smp = data[w * wlen + it];
              double f[2] = {smp.tau[j], 1.0};
              double Pf[2] = {P2[0] * f[0] + P2[1] * f[1], P2[2] * f[0] + P2[3] * f[1]};
              double den = 1 + f[0] * Pf[0] + f[1] * Pf[1];
              double e = smp.qdd[j] - (th2[0] * f[0] + th2[1] * f[1]);
              th2[0] += Pf[0] * e / den; th2[1] += Pf[1] * e / den;
              P2[0] -= Pf[0] * Pf[0] / den; P2[1] -= Pf[0] * Pf[1] / den;
              P2[2] -= Pf[1] * Pf[0] / den; P2[3] -= Pf[1] * Pf[1] / den;
            }
            if (th2[0] < 0) ++flips;
          }
        }
      }
      acc_a.add(100.0 * okA / nval);
      acc_b.add(100.0 * okB / nval);
      acc_c.add(100.0 * okC / nval);
      sign_a.add(flips);
    }
    std::puts("C   model-class ablation (same plant, same single babble):");
    row("C", "(a) per-joint local: valid [%]", acc_a);
    row("C", "(b) qdd-space MIMO: valid [%]", acc_b);
    row("C", "(c) torque-space global: valid [%]", acc_c);
    row("C", "(a) sign flips / 60 local fits", sign_a);
  }

  if (csv) std::fclose(csv);
  std::puts("paper_stats: done (paper/stats/results.csv)");
  return 0;
}
