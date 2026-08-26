// spatial_rne.h — the tree-generic regressor GENERATOR (MASTER_PLAN artifact 1).
//
// Replaces every hand-written per-body regressor: given a kinematic tree
// (revolute joints; per joint a parent, a local axis, and a local offset —
// all self-measurable), emit the exact linear-in-parameters torque regressor
//   tau = Y(q, qd, qdd) * PI
// where PI stacks, per link, the classical 10 inertial parameters expressed
// in the LINK frame (so they are constants):
//   [ m,  h=(m cx, m cy, m cz),  I=(Ixx, Ixy, Ixz, Iyy, Iyz, Izz) about the
//     link-frame ORIGIN ]
// plus, per joint, a viscous-friction column (qd_j) and a rotor/armature
// column (qdd_j).  P = 12 * N.
//
// Frame convention (chosen so a q=0 kinematic probe fills the tree directly):
// link frame i coincides with the WORLD frame at q = 0.  Then the local axis
// is the world axis measured at q=0 and the local offset is the world anchor
// difference at q=0 — "the robot knows its own skeleton" needs one still
// posture, nothing more.
//
// Gravity uses the standard base-acceleration trick: a_base = -g.
// Identifiability: only base-parameter combinations are identifiable; the
// lambda=1 RLS is rank-deficiency-tolerant (null directions simply never
// close), so predictions are well-defined throughout — same discipline as
// GlobalDyn.
#pragma once

#include <cmath>

#include "usk/se3.h"

namespace usk {

struct SpatialTree {
  static constexpr int MAXN = 8;
  int n = 0;
  int parent[MAXN];        // parent joint index, -1 for the base child
  Vec3 axis[MAXN];        // joint axis in the link-local (= world at q=0) frame
  Vec3 off[MAXN];         // joint origin offset from parent origin, parent-local
  static constexpr int PPL = 10;                    // inertial params per link
  int P() const { return 12 * n; }                  // + friction + rotor per joint

  // ---- forward kinematics/kinetics scratch ----
  struct KState {
    Vec3 w[MAXN], dw[MAXN], a[MAXN], p[MAXN];
    double R[MAXN][9];                              // link->world rotation
  };

  static void rot_axis(const Vec3& u, double th, double* R) {
    double c = std::cos(th), s = std::sin(th), C = 1 - c;
    R[0] = c + u.x * u.x * C;     R[1] = u.x * u.y * C - u.z * s; R[2] = u.x * u.z * C + u.y * s;
    R[3] = u.y * u.x * C + u.z * s; R[4] = c + u.y * u.y * C;     R[5] = u.y * u.z * C - u.x * s;
    R[6] = u.z * u.x * C - u.y * s; R[7] = u.z * u.y * C + u.x * s; R[8] = c + u.z * u.z * C;
  }
  static Vec3 mul(const double* R, const Vec3& v) {
    return {R[0] * v.x + R[1] * v.y + R[2] * v.z,
            R[3] * v.x + R[4] * v.y + R[5] * v.z,
            R[6] * v.x + R[7] * v.y + R[8] * v.z};
  }
  static void mulm(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        C[i * 3 + j] = 0;
        for (int k = 0; k < 3; ++k) C[i * 3 + j] += A[i * 3 + k] * B[k * 3 + j];
      }
  }
  static Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  }

  // propagate kinematics for (q, qd, qdd) under gravity g (world, e.g. (0,0,-9.81))
  void kin(const double* q, const double* qd, const double* qdd, const Vec3& g,
           KState& K) const {
    for (int i = 0; i < n; ++i) {
      int pi = parent[i];
      double Rloc[9];
      rot_axis(axis[i], q[i], Rloc);
      Vec3 wax, wp{0, 0, 0}, dwp{0, 0, 0};
      if (pi < 0) {
        for (int k = 0; k < 9; ++k) K.R[i][k] = Rloc[k];
        K.p[i] = off[i];
        K.a[i] = {-g.x, -g.y, -g.z};
        wax = axis[i];
      } else {
        mulm(K.R[pi], Rloc, K.R[i]);
        Vec3 d = mul(K.R[pi], off[i]);
        K.p[i] = {K.p[pi].x + d.x, K.p[pi].y + d.y, K.p[pi].z + d.z};
        Vec3 t1 = cross(K.dw[pi], d), t2 = cross(K.w[pi], cross(K.w[pi], d));
        K.a[i] = {K.a[pi].x + t1.x + t2.x, K.a[pi].y + t1.y + t2.y,
                  K.a[pi].z + t1.z + t2.z};
        wax = mul(K.R[pi], axis[i]);
        wp = K.w[pi];
        dwp = K.dw[pi];
      }
      Vec3 gyro = cross(wp, {wax.x * qd[i], wax.y * qd[i], wax.z * qd[i]});
      K.w[i] = {wp.x + wax.x * qd[i], wp.y + wax.y * qd[i], wp.z + wax.z * qd[i]};
      K.dw[i] = {dwp.x + wax.x * qdd[i] + gyro.x, dwp.y + wax.y * qdd[i] + gyro.y,
                 dwp.z + wax.z * qdd[i] + gyro.z};
    }
  }

  // Y is row-major n x P().  Fills the full regressor at one state.
  void regressor(const double* q, const double* qd, const double* qdd,
                 const Vec3& g, double* Y) const {
    KState K;
    kin(q, qd, qdd, g, K);
    const int P_ = P();
    for (int i = 0; i < n * P_; ++i) Y[i] = 0;
    // world joint axes (for tau projection): axis of joint j rotates with parent
    Vec3 wax[MAXN];
    for (int j = 0; j < n; ++j)
      wax[j] = (parent[j] < 0) ? axis[j] : mul(K.R[parent[j]], axis[j]);
    // per link k: build the 6x10 wrench regressor about the link origin, then
    // transport down the ancestor chain and project on each ancestor's axis
    for (int k = 0; k < n; ++k) {
      const Vec3 w = K.w[k], dw = K.dw[k], a = K.a[k];
      const double* R = K.R[k];
      // columns: force f_col[c], torque n_col[c] for c in 0..9
      Vec3 f_col[PPL], n_col[PPL];
      // m:
      f_col[0] = a;
      n_col[0] = {0, 0, 0};
      // h (local) -> world hw = R e_c
      for (int c = 0; c < 3; ++c) {
        Vec3 e{c == 0 ? 1.0 : 0.0, c == 1 ? 1.0 : 0.0, c == 2 ? 1.0 : 0.0};
        Vec3 hw = mul(R, e);
        f_col[1 + c] = {cross(dw, hw).x + cross(w, cross(w, hw)).x,
                        cross(dw, hw).y + cross(w, cross(w, hw)).y,
                        cross(dw, hw).z + cross(w, cross(w, hw)).z};
        n_col[1 + c] = cross(hw, a);
      }
      // I (6 symmetric basis in local frame): world Iw = R E R^T
      static const int bi[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
      for (int c = 0; c < 6; ++c) {
        double E[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        E[bi[c][0] * 3 + bi[c][1]] = 1;
        E[bi[c][1] * 3 + bi[c][0]] = 1;
        if (bi[c][0] == bi[c][1]) E[bi[c][0] * 4] = 1;
        double RE[9], REW[9];
        mulm(R, E, RE);
        double Rt[9] = {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]};
        mulm(RE, Rt, REW);
        Vec3 Idw = mul(REW, dw), Iw2 = mul(REW, w);
        f_col[4 + c] = {0, 0, 0};
        n_col[4 + c] = {Idw.x + cross(w, Iw2).x, Idw.y + cross(w, Iw2).y,
                        Idw.z + cross(w, Iw2).z};
      }
      // transport to every ancestor joint j (path k -> root)
      for (int j = k; j >= 0; j = parent[j]) {
        Vec3 r{K.p[k].x - K.p[j].x, K.p[k].y - K.p[j].y, K.p[k].z - K.p[j].z};
        for (int c = 0; c < PPL; ++c) {
          Vec3 nn = {n_col[c].x + cross(r, f_col[c]).x,
                      n_col[c].y + cross(r, f_col[c]).y,
                      n_col[c].z + cross(r, f_col[c]).z};
          Y[j * P_ + k * PPL + c] +=
              wax[j].x * nn.x + wax[j].y * nn.y + wax[j].z * nn.z;
        }
        if (parent[j] < 0) break;
      }
    }
    // friction + rotor columns
    for (int j = 0; j < n; ++j) {
      Y[j * P_ + PPL * n + j] = qd[j];
      Y[j * P_ + PPL * n + n + j] = qdd[j];
    }
  }

  // convenience: inverse dynamics for GIVEN parameters PI (length P())
  void rne(const double* q, const double* qd, const double* qdd, const Vec3& g,
           const double* PI, double* tau) const {
    double Y[MAXN * 12 * MAXN];
    regressor(q, qd, qdd, g, Y);
    const int P_ = P();
    for (int j = 0; j < n; ++j) {
      tau[j] = 0;
      for (int c = 0; c < P_; ++c) tau[j] += Y[j * P_ + c] * PI[c];
    }
  }
};

// lambda=1 RLS over the generated regressor — the GlobalDyn discipline
// (dead zone, no forgetting) on the tree-generic basis.
struct SpatialDyn {
  static constexpr int MAXP = 12 * SpatialTree::MAXN;
  const SpatialTree* T;
  int n = 0, P = 0;
  double th[SpatialTree::MAXN][MAXP];
  double Pm[SpatialTree::MAXN][MAXP * MAXP];
  double resEma = 0.5;

  explicit SpatialDyn(const SpatialTree* tree) : T(tree) {
    n = T->n;
    P = T->P();
    for (int r = 0; r < n; ++r) {
      for (int i = 0; i < P; ++i) th[r][i] = 0;
      for (int i = 0; i < P * P; ++i) Pm[r][i] = 0;
      for (int i = 0; i < P; ++i) Pm[r][i * P + i] = 5.0;
    }
  }

  void observe(const double* tau, const double* q, const double* qd,
               const double* qdd, const Vec3& g, bool sat = false) {
    double Y[SpatialTree::MAXN * MAXP];
    T->regressor(q, qd, qdd, g, Y);
    double worst = 0;
    for (int r = 0; r < n; ++r) {
      double p = 0;
      for (int i = 0; i < P; ++i) p += th[r][i] * Y[r * P + i];
      worst = std::fmax(worst, std::fabs(tau[r] - p));
    }
    resEma = 0.995 * resEma + 0.005 * worst;
    if (sat) return;
    for (int r = 0; r < n; ++r) {
      const double* y = Y + r * P;
      double p = 0;
      for (int i = 0; i < P; ++i) p += th[r][i] * y[i];
      double e = tau[r] - p;
      if (std::fabs(e) < 0.2) continue;
      double Pf[MAXP], den = 1.0;
      for (int i = 0; i < P; ++i) {
        Pf[i] = 0;
        for (int k = 0; k < P; ++k) Pf[i] += Pm[r][i * P + k] * y[k];
        den += y[i] * Pf[i];
      }
      for (int i = 0; i < P; ++i) th[r][i] += Pf[i] * e / den;
      for (int i = 0; i < P; ++i)
        for (int k = 0; k < P; ++k) Pm[r][i * P + k] -= Pf[i] * Pf[k] / den;
    }
  }

  void feedforward(const double* q, const double* qd, const double* qdd,
                   const Vec3& g, double* tau) const {
    double Y[SpatialTree::MAXN * MAXP];
    T->regressor(q, qd, qdd, g, Y);
    for (int r = 0; r < n; ++r) {
      tau[r] = 0;
      for (int i = 0; i < P; ++i) tau[r] += th[r][i] * Y[r * P + i];
    }
  }
};

}  // namespace usk
