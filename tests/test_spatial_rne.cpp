// Gates for the tree-generic regressor generator (MASTER_PLAN artifact 1):
//  SR1  EXACT planar equivalence: on the 3R chain, the generated spatial
//       inverse dynamics reproduces the hand-written PlanarArm::rne to 1e-9
//       over random states — the old special case is now a generated case.
//  SR2  a NON-planar (UR-style z,y,y) chain: simulate with ground-truth
//       parameters, identify with the generated regressor via lambda=1 RLS,
//       then predict required torques on a random workspace sweep: >95% valid.
//  SR3  payload honesty: add a point mass at the tip of the simulated plant
//       only — the identified model's prediction gap reproduces the payload's
//       gravity torque (functional mass readout within 10%).
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm.h"
#include "usk/philox.h"
#include "usk/spatial_rne.h"

using namespace usk;

// planar 3R as a spatial tree: axes -y, links along +x, base at origin
static SpatialTree planar_tree(const double* L) {
  SpatialTree T;
  T.n = 3;
  for (int i = 0; i < 3; ++i) {
    T.parent[i] = i - 1;
    T.axis[i] = {0, -1, 0};
    T.off[i] = {i == 0 ? 0.0 : L[i - 1], 0, 0};
  }
  return T;
}

// classical 10 params for a thin rod of mass m, length L along +x, about the
// link ORIGIN: h = (mL/2, 0, 0); Iyy = Izz = mL^2/3 (com mL^2/12 + parallel axis)
static void rod_params(double m, double L, double* pi10) {
  for (int i = 0; i < 10; ++i) pi10[i] = 0;
  pi10[0] = m;
  pi10[1] = m * L / 2;
  pi10[7] = m * L * L / 3;   // Iyy
  pi10[9] = m * L * L / 3;   // Izz
}

int main() {
  Rng rng(2026);

  // ---------------- SR1: exact planar equivalence ----------------
  {
    PlanarArm A;                     // the hand-written reference
    SpatialTree T = planar_tree(A.L);
    double PI[36] = {0};
    for (int k = 0; k < 3; ++k) rod_params(A.m[k], A.L[k], PI + 10 * k);
    // no friction/rotor in the comparison
    static const std::function<Vec2(Vec2)> gv = [](Vec2) { return Vec2{0.0, -9.81}; };
    double worst = 0;
    for (int s = 0; s < 300; ++s) {
      double q[3], qd[3], qdd[3], t_pl[3], t_sp[3];
      for (int j = 0; j < 3; ++j) {
        q[j] = rng.uniform(-2.5, 2.5);
        qd[j] = rng.uniform(-3, 3);
        qdd[j] = rng.uniform(-10, 10);
      }
      A.payload = 0;
      A.rne(q, qd, qdd, gv, t_pl);
      T.rne(q, qd, qdd, {0, 0, -9.81}, PI, t_sp);
      for (int j = 0; j < 3; ++j) worst = std::fmax(worst, std::fabs(t_pl[j] - t_sp[j]));
    }
    std::printf("SR1 planar equivalence: worst |tau_planar - tau_spatial| = %.2e\n", worst);
    assert(worst < 1e-9);
  }

  // ---------------- SR2: non-planar chain, identify + sweep ----------------
  SpatialTree U;                     // UR-style: axes z, y, y
  {
    U.n = 3;
    U.parent[0] = -1; U.parent[1] = 0; U.parent[2] = 1;
    U.axis[0] = {0, 0, 1};
    U.axis[1] = {0, 1, 0};
    U.axis[2] = {0, 1, 0};
    U.off[0] = {0, 0, 0.2};
    U.off[1] = {0, 0.12, 0.15};
    U.off[2] = {0.35, 0, 0};
  }
  // ground-truth plant: rods with OFF-center extras (not in the rod special case)
  double PI_true[36] = {0};
  rod_params(3.0, 0.35, PI_true + 0);
  rod_params(2.0, 0.30, PI_true + 10);
  rod_params(1.0, 0.22, PI_true + 20);
  PI_true[2] = 0.4;                  // link0 h_y: off-axis first moment
  PI_true[10 + 3] = -0.15;           // link1 h_z
  PI_true[4] = 0.05;                 // link0 Ixx extra
  PI_true[30] = 0.5; PI_true[31] = 0.4; PI_true[32] = 0.3;   // viscous friction
  PI_true[33] = 0.08; PI_true[34] = 0.08; PI_true[35] = 0.05; // rotor armature
  const Vec3 G{0, 0, -9.81};

  // forward dynamics from the generated model itself is off the table for the
  // plant (that would be circular); build M(q), b via unit-qdd RNE on the TRUE
  // parameters — exact classical construction, independent of the identifier.
  auto plant_step = [&](double* q, double* qd, const double* tau, double dt) {
    double M[9], bias[3], col[3], z3[3] = {0, 0, 0}, e[3];
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) e[k] = (k == j) ? 1.0 : 0.0;
      double PI_nofric[36];
      for (int i = 0; i < 36; ++i) PI_nofric[i] = PI_true[i];
      for (int i = 30; i < 33; ++i) PI_nofric[i] = 0;   // fric col is qd-driven
      U.rne(q, z3, e, {0, 0, 0}, PI_nofric, col);        // rotor col included
      for (int i = 0; i < 3; ++i) M[i * 3 + j] = col[i];
    }
    U.rne(q, qd, z3, G, PI_true, bias);                  // gravity+coriolis+fric
    double rhs[3];
    for (int i = 0; i < 3; ++i) rhs[i] = tau[i] - bias[i];
    // solve 3x3
    double a = M[0], b2 = M[1], c = M[2], d = M[3], ee = M[4], f = M[5],
           g2 = M[6], h = M[7], i2 = M[8];
    double det = a * (ee * i2 - f * h) - b2 * (d * i2 - f * g2) + c * (d * h - ee * g2);
    double qdd[3] = {
        (rhs[0] * (ee * i2 - f * h) - b2 * (rhs[1] * i2 - f * rhs[2]) +
         c * (rhs[1] * h - ee * rhs[2])) / det,
        (a * (rhs[1] * i2 - f * rhs[2]) - rhs[0] * (d * i2 - f * g2) +
         c * (d * rhs[2] - rhs[1] * g2)) / det,
        (a * (ee * rhs[2] - rhs[1] * h) - b2 * (d * rhs[2] - rhs[1] * g2) +
         rhs[0] * (d * h - ee * g2)) / det};
    for (int i = 0; i < 3; ++i) { qd[i] += qdd[i] * dt; q[i] += qd[i] * dt; }
  };

  SpatialDyn D(&U);
  {
    const double dt = 0.001;
    // persistent excitation demands coverage of the VALIDATION region: two
    // babble episodes around different postures, wide amplitude
    const double homes[2][3] = {{0.3, -0.8, 0.9}, {-0.6, 0.5, -0.7}};
    const double Kp[3] = {160, 90, 30}, Kd[3] = {22, 12, 4};
    for (int ep = 0; ep < 2; ++ep) {
      double q[3] = {homes[ep][0], homes[ep][1], homes[ep][2]}, qd[3] = {0, 0, 0};
      for (int i = 0; i < 12000; ++i) {
        double ts = i * dt, tau[3], qb[3] = {qd[0], qd[1], qd[2]};
        for (int j = 0; j < 3; ++j) {
          double qref = homes[ep][j] + 0.9 * std::sin((1.0 + 0.4 * j) * ts + j)
                      + 0.35 * std::sin((2.6 + 0.5 * j) * ts + 2 * j);
          tau[j] = Kp[j] * (qref - q[j]) - Kd[j] * qd[j];
        }
        double qprev[3] = {q[0], q[1], q[2]};
        plant_step(q, qd, tau, dt);
        double qdd_m[3];
        for (int j = 0; j < 3; ++j) qdd_m[j] = (qd[j] - qb[j]) / dt;
        D.observe(tau, qprev, qb, qdd_m, G);
      }
    }
    int ok = 0;
    const int NS = 400;
    for (int s = 0; s < NS; ++s) {
      double q2[3], qd2[3], qdd2[3], t_true[3], t_pred[3];
      for (int j = 0; j < 3; ++j) {
        q2[j] = rng.uniform(-1.5, 1.5);
        qd2[j] = rng.uniform(-2, 2);
        qdd2[j] = rng.uniform(-6, 6);
      }
      U.rne(q2, qd2, qdd2, G, PI_true, t_true);
      D.feedforward(q2, qd2, qdd2, G, t_pred);
      double num = 0, den = 0;
      for (int j = 0; j < 3; ++j) {
        num += (t_pred[j] - t_true[j]) * (t_pred[j] - t_true[j]);
        den += t_true[j] * t_true[j];
      }
      if (std::sqrt(num) / (std::sqrt(den) + 3.0) < 0.08) ++ok;
    }
    std::printf("SR2 non-planar identify: res=%.3f sweep %d/%d valid\n",
                D.resEma, ok, NS);
    assert(ok > 0.95 * NS);
  }

  // ---------------- SR3: payload gravity torque reproduced functionally ----------------
  {
    // plant gains a 1.2 kg point mass at the tip of link 2 (0.22 m out)
    double PI_load[36];
    for (int i = 0; i < 36; ++i) PI_load[i] = PI_true[i];
    PI_load[20 + 0] += 1.2;
    PI_load[20 + 1] += 1.2 * 0.22;
    PI_load[20 + 7] += 1.2 * 0.22 * 0.22;
    PI_load[20 + 9] += 1.2 * 0.22 * 0.22;
    double qs[3] = {0.4, -0.7, 0.5}, z3[3] = {0, 0, 0};
    double t_load[3], t_id[3];
    U.rne(qs, z3, z3, G, PI_load, t_load);
    D.feedforward(qs, z3, z3, G, t_id);
    // gap on the shoulder-lift row vs analytic payload gravity moment
    double gap = std::fabs(t_load[1] - t_id[1]);
    SpatialTree::KState K;
    U.kin(qs, z3, z3, G, K);
    Vec3 tip = K.p[2];
    Vec3 ax1 = SpatialTree::mul(K.R[0], Vec3{0, 1, 0});
    Vec3 d{tip.x - K.p[1].x + 0.22 * K.R[2][0], tip.y - K.p[1].y + 0.22 * K.R[2][3],
            tip.z - K.p[1].z + 0.22 * K.R[2][6]};
    Vec3 f{0, 0, -1.2 * 9.81};
    Vec3 mo = SpatialTree::cross(d, f);
    double expect = std::fabs(ax1.x * mo.x + ax1.y * mo.y + ax1.z * mo.z);
    std::printf("SR3 payload: prediction gap %.2f Nm vs analytic payload moment %.2f Nm\n",
                gap, expect);
    assert(std::fabs(gap - expect) / std::fmax(expect, 1e-9) < 0.10);
  }

  std::puts("test_spatial_rne: OK");
  return 0;
}
