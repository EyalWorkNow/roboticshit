#pragma once
// Articulated-arm plant + per-joint adaptive law, host reference (USK_SPEC.md §4-L7).
// PlanarArm: 3R chain in the vertical x-z plane with EXACT coupled dynamics
//   M(q) qdd + b(q,qd) + g(q) = gain ∘ tau  — built per step from planar recursive
// Newton-Euler (columns of M via unit-qdd passes), payload as a point mass at the
// EE, per-joint motor gains, viscous friction, and external field accel (gravity /
// wind / zone fields) sampled PER LINK at its center of mass.
// Self-calibration: EE position is LINEAR in the link lengths given joint angles —
// a babbling episode + RLS recovers the body (this is L1's "learn your own body",
// run before any task; the demo's visible calibration phase).
// JointAdaptive: per-joint model qdd = a*tau + Σ_k (c_k cos φ_k + s_k sin φ_k) - β qd
// (exact gravity structure for a planar chain; inertial coupling lands in the
// innovation and is handled by feedback + noise-scaled covariance resets).
#include <cmath>
#include <functional>
#include <vector>

namespace usk {

struct Vec2 { double x, z; };
inline Vec2 v2add(Vec2 a, Vec2 b){ return {a.x+b.x, a.z+b.z}; }
inline Vec2 v2sc(Vec2 a, double s){ return {a.x*s, a.z*s}; }
inline double v2cross(Vec2 a, Vec2 b){ return a.x*b.z - a.z*b.x; }

class PlanarArm {
 public:
  static constexpr int N = 3;
  double L[N] = {0.42, 0.36, 0.25};
  double m[N] = {3.0, 2.2, 1.2};
  double q[N] = {1.2, -0.9, -0.4}, qd[N] = {0, 0, 0};
  double gain[N] = {1, 1, 1};
  double fric = 0.8;               // viscous joint friction, scaled by drag_mult
  double drag_mult = 1.0;
  double payload = 0.0;            // point mass at the EE
  Vec2 base{0, 0};
  // external field accel at a world point (gravity + wind + operator zones)
  std::function<Vec2(Vec2)> field = [](Vec2){ return Vec2{0, -9.81}; };

  void fk(const double* qq, Vec2 p[N + 1], double phi[N]) const {
    p[0] = base; double a = 0;
    for (int i = 0; i < N; ++i) {
      a += qq[i]; phi[i] = a;
      p[i + 1] = v2add(p[i], {L[i] * std::cos(a), L[i] * std::sin(a)});
    }
  }
  Vec2 ee() const { Vec2 p[N + 1]; double phi[N]; fk(q, p, phi); return p[N]; }
  double ee_angle() const { return q[0] + q[1] + q[2]; }

  // planar RNE: joint torques for state (q,qd,qdd) under per-point field `fld`
  // (pass zero-field + zero qd to build M columns)
  void rne(const double* qq, const double* qqd, const double* qdd,
           const std::function<Vec2(Vec2)>& fld, double* tau) const {
    Vec2 p[N + 1]; double phi[N];
    fk(qq, p, phi);
    double w = 0, al = 0;
    Vec2 v{0, 0}, a{0, 0};
    Vec2 ac[N], c[N], aee{0, 0};
    for (int i = 0; i < N; ++i) {
      w += qqd[i]; al += qdd[i];
      Vec2 u{std::cos(phi[i]), std::sin(phi[i])}, n{-u.z, u.x};
      double r = 0.5 * L[i];
      c[i] = v2add(p[i], v2sc(u, r));
      ac[i] = v2add(a, v2add(v2sc(n, al * r), v2sc(u, -w * w * r)));
      a = v2add(a, v2add(v2sc(n, al * L[i]), v2sc(u, -w * w * L[i])));
      v = v2add(v, v2sc(n, w * L[i]));
      if (i == N - 1) aee = a;
    }
    Vec2 F[N], Fp{0, 0};
    double Nm[N];
    double wsum = 0, asum = 0;
    for (int i = 0; i < N; ++i) {
      wsum += qqd[i]; asum += qdd[i];
      double I = m[i] * L[i] * L[i] / 12.0;
      F[i] = v2sc(v2add(ac[i], v2sc(fld(c[i]), -1.0)), m[i]);
      Nm[i] = I * asum;  // cumulative angular accel of link i
    }
    (void)wsum;
    if (payload > 0) Fp = v2sc(v2add(aee, v2sc(fld(p[N]), -1.0)), payload);
    for (int j = 0; j < N; ++j) {
      double t = 0;
      for (int i = j; i < N; ++i)
        t += v2cross(v2add(c[i], v2sc(p[j], -1.0)), F[i]) + Nm[i];
      if (payload > 0) t += v2cross(v2add(p[N], v2sc(p[j], -1.0)), Fp);
      tau[j] = t;
    }
  }

  // exact forward dynamics: solve M qdd = gain∘tau_cmd - bias - friction
  void step(const double* tau_cmd, double dt) {
    static const std::function<Vec2(Vec2)> zero = [](Vec2){ return Vec2{0, 0}; };
    double M[N * N], bias[N], col[N], zq[N] = {0, 0, 0}, e[N];
    for (int j = 0; j < N; ++j) {
      for (int k = 0; k < N; ++k) e[k] = (k == j) ? 1.0 : 0.0;
      rne(q, zq, e, zero, col);
      for (int i = 0; i < N; ++i) M[i * N + j] = col[i];
    }
    rne(q, qd, zq, field, bias);
    double rhs[N];
    for (int i = 0; i < N; ++i)
      rhs[i] = gain[i] * tau_cmd[i] - bias[i] - fric * drag_mult * qd[i];
    solve3(M, rhs);
    for (int i = 0; i < N; ++i) { qd[i] += rhs[i] * dt; q[i] += qd[i] * dt; }
  }

  // true effective per-joint gain-to-accel (diag of M^-1 scaled) for audit only
  double alpha_true(int j) const {
    static const std::function<Vec2(Vec2)> zero = [](Vec2){ return Vec2{0, 0}; };
    double M[N * N], col[N], zq[N] = {0, 0, 0}, e[N];
    for (int jj = 0; jj < N; ++jj) {
      for (int k = 0; k < N; ++k) e[k] = (k == jj) ? 1.0 : 0.0;
      rne(q, zq, e, zero, col);
      for (int i = 0; i < N; ++i) M[i * N + jj] = col[i];
    }
    double rhs[N] = {0, 0, 0}; rhs[j] = 1.0;
    solve3(M, rhs);
    return gain[j] * rhs[j];
  }

  static void solve3(double* A, double* b) {   // Gaussian elim, partial pivot
    int idx[3] = {0, 1, 2};
    for (int k = 0; k < 3; ++k) {
      int p = k;
      for (int i = k + 1; i < 3; ++i)
        if (std::fabs(A[idx[i] * 3 + k]) > std::fabs(A[idx[p] * 3 + k])) p = i;
      std::swap(idx[k], idx[p]);
      for (int i = k + 1; i < 3; ++i) {
        double f = A[idx[i] * 3 + k] / A[idx[k] * 3 + k];
        for (int j = k; j < 3; ++j) A[idx[i] * 3 + j] -= f * A[idx[k] * 3 + j];
        b[idx[i]] -= f * b[idx[k]];
      }
    }
    double out[3];
    for (int k = 2; k >= 0; --k) {
      double s = b[idx[k]];
      for (int j = k + 1; j < 3; ++j) s -= A[idx[k] * 3 + j] * out[j];
      out[k] = s / A[idx[k] * 3 + k];
    }
    for (int k = 0; k < 3; ++k) b[k] = out[k];
  }

  // analytic Jacobian d(ee)/dq from (possibly ESTIMATED) lengths
  static void jacobian(const double* lens, const double* qq, double J[2 * N]) {
    double a = 0, phi[N];
    for (int i = 0; i < N; ++i) { a += qq[i]; phi[i] = a; }
    for (int j = 0; j < N; ++j) {
      double jx = 0, jz = 0;
      for (int i = j; i < N; ++i) { jx += -lens[i] * std::sin(phi[i]); jz += lens[i] * std::cos(phi[i]); }
      J[0 * N + j] = jx; J[1 * N + j] = jz;
    }
  }
};

// MIMO adaptive law — per-joint DECOUPLED models are provably inadequate here:
// the true map is qdd = M^-1(q)(gain∘tau - ...) and the M^-1 coupling makes a
// scalar qdd_j-on-tau_j regression biased to the point of sign flips (observed).
// Model:  qdd = A tau + Σ_k (c_k cos φ_k + s_k sin φ_k) - β ∘ qd,  A ∈ R^{3x3}
// (A tracks M^-1·gain around the current posture; posture drift is handled by
// forgetting + innovation-gated covariance resets — resets reopen P, KEEP theta).
// All three rows share the regressor, so ONE 12-dim P serves all rows.
// regressor: [tau1 tau2 tau3, cosφ1..3, sinφ1..3, -qd_j(row-specific slot x3)]
// (β enters per-row; to keep the shared-P structure we put -qd_k for all k and
// let each row pick out its own damping — cross terms simply fit small values.)
struct ArmAdaptive {
  static constexpr int P = 12;
  double th[3][P] = {};            // row j: qdd_j coefficients
  double Pm[P * P];
  double resEma = 0.5;
  int pinned = 0, cool = 0;

  ArmAdaptive() { th[0][0] = th[1][1] = th[2][2] = 2.0; init(); }
  void init(double p0 = 30.0) {   // reopen covariance only; theta persists
    for (int i = 0; i < P * P; ++i) Pm[i] = 0;
    for (int i = 0; i < P; ++i) Pm[i * P + i] = p0;
  }
  static void regress(const double tau[3], const double phi_ang[3], const double qd[3],
                      double* phi) {
    for (int k = 0; k < 3; ++k) phi[k] = tau[k];
    for (int k = 0; k < 3; ++k) { phi[3 + k] = std::cos(phi_ang[k]); phi[6 + k] = std::sin(phi_ang[k]); }
    for (int k = 0; k < 3; ++k) phi[9 + k] = -qd[k];
  }
  void observe(const double qdd_meas[3], const double tau[3], const double phi_ang[3],
               const double qd[3], bool saturated = false, bool exogenous = false) {
    // a KNOWN exogenous force (contact with a declared obstacle) explains the
    // innovation — it is a fact, not an anomaly: no learning, no envelope debit
    // (the ledger philosophy applied to the identifier)
    if (exogenous) return;
    double phi[P];
    regress(tau, phi_ang, qd, phi);
    if (cool > 0) --cool;
    double worst = 0, pred[3];
    for (int r = 0; r < 3; ++r) {
      pred[r] = 0;
      for (int i = 0; i < P; ++i) pred[r] += th[r][i] * phi[i];
      worst = std::fmax(worst, std::fabs(qdd_meas[r] - pred[r]));
    }
    resEma = 0.995 * resEma + 0.005 * worst;
    // envelope: an innovation the resets CANNOT bring down means the plant left
    // the model class (dead motor: demands saturate, updates freeze, error stays)
    pinned = (resEma > 15.0) ? pinned + 1 : 0;
    if (saturated) return;  // clipped torque violates the linear model — no RLS
    if (worst > std::fmax(2.0, 8.0 * resEma) && cool == 0) { init(); cool = 30; }
    double Pp[P], den = 0.995;
    for (int i = 0; i < P; ++i) {
      Pp[i] = 0;
      for (int j = 0; j < P; ++j) Pp[i] += Pm[i * P + j] * phi[j];
      den += phi[i] * Pp[i];
    }
    for (int r = 0; r < 3; ++r) {
      double e = qdd_meas[r] - pred[r];
      for (int i = 0; i < P; ++i) th[r][i] += Pp[i] / den * e;
    }
    for (int i = 0; i < P; ++i)
      for (int j = 0; j < P; ++j) Pm[i * P + j] = (Pm[i * P + j] - Pp[i] * Pp[j] / den) / 0.995;
  }
  // solve A tau = u - g_hat + beta∘qd for tau (regularized 3x3)
  void torque(const double u_des[3], const double phi_ang[3], const double qd[3],
              double* tau) const {
    double A[9], rhs[3];
    for (int r = 0; r < 3; ++r) {
      for (int k = 0; k < 3; ++k) A[r * 3 + k] = th[r][k];
      double bias = 0;
      for (int k = 0; k < 3; ++k)
        bias += th[r][3 + k] * std::cos(phi_ang[k]) + th[r][6 + k] * std::sin(phi_ang[k]);
      double damp = 0;
      for (int k = 0; k < 3; ++k) damp += th[r][9 + k] * qd[k];
      rhs[r] = u_des[r] - bias + damp;
    }
    // Tikhonov: (A^T A + lam I) tau = A^T rhs
    double AtA[9], Atb[3];
    for (int i = 0; i < 3; ++i) {
      Atb[i] = 0;
      for (int r = 0; r < 3; ++r) Atb[i] += A[r * 3 + i] * rhs[r];
      for (int j = 0; j < 3; ++j) {
        double s = 0;
        for (int r = 0; r < 3; ++r) s += A[r * 3 + i] * A[r * 3 + j];
        AtA[i * 3 + j] = s + (i == j ? 0.02 : 0.0);
      }
    }
    PlanarArm::solve3(AtA, Atb);
    for (int i = 0; i < 3; ++i) tau[i] = Atb[i];
  }
};

// self-calibration (L1): EE position is linear in link lengths given angles.
// Feed (q, observed ee) samples from a babbling episode; returns length estimates.
struct LengthCalib {
  double th[3] = {0.3, 0.3, 0.3};
  double Pm[9];
  void init() { for (int i = 0; i < 9; ++i) Pm[i] = 0; for (int i = 0; i < 3; ++i) Pm[i * 3 + i] = 10; }
  void row(double y, const double phi[3]) {
    double Pp[3], den = 1.0;
    for (int i = 0; i < 3; ++i) {
      Pp[i] = 0;
      for (int j = 0; j < 3; ++j) Pp[i] += Pm[i * 3 + j] * phi[j];
      den += phi[i] * Pp[i];
    }
    double e = y;
    for (int i = 0; i < 3; ++i) e -= th[i] * phi[i];
    for (int i = 0; i < 3; ++i) th[i] += Pp[i] / den * e;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) Pm[i * 3 + j] -= Pp[i] * Pp[j] / den;
  }
  void observe(const double* qq, Vec2 ee_obs, Vec2 base) {
    double a = 0, cx[3], cz[3];
    for (int i = 0; i < 3; ++i) { a += qq[i]; cx[i] = std::cos(a); cz[i] = std::sin(a); }
    row(ee_obs.x - base.x, cx);
    row(ee_obs.z - base.z, cz);
  }
};

}  // namespace usk
