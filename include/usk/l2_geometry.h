#pragma once
// L2 Geometric Substrate, host reference (USK_SPEC.md §4-L2, Eqs. 5.2-5.5, 5.9, 5.11).
//  - Se3Ekf: 12-state error-state EKF on SE(3): body-frame error e = Log(Xhat^-1 X),
//    constant-twist model, pose observations Z = X*Exp(n). Joseph-form update (fp64
//    policy §7.5). Wk-5 gate: NIS in the chi^2_6 95% band over a 10-min trace.
//  - MomentumObserver: first-order residual estimator of external generalized force
//    (De Luca-Mattone form, gravity/Coriolis-free reference plant; regressor terms
//    join when L1's dynamic identification lands).
//  - Cusum: Page's test on the residual norm for contact onset.
#include <cmath>
#include <vector>

#include "usk/se3.h"

namespace usk {

namespace l2detail {

// C = A(nxk) * B(kxm), row-major
inline void mm(const double* A, const double* B, double* C, int n, int k, int m) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) {
      double s = 0;
      for (int t = 0; t < k; ++t) s += A[i * k + t] * B[t * m + j];
      C[i * m + j] = s;
    }
}

// solve S * X = B for X (n x m), S symmetric positive definite, in-place Cholesky
inline void chol_solve(std::vector<double> S, double* B, int n, int m) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = S[i * n + j];
      for (int k = 0; k < j; ++k) s -= S[i * n + k] * S[j * n + k];
      S[i * n + j] = (i == j) ? std::sqrt(s) : s / S[j * n + j];
    }
  }
  for (int c = 0; c < m; ++c) {  // forward then back substitution per column
    for (int i = 0; i < n; ++i) {
      double s = B[i * m + c];
      for (int k = 0; k < i; ++k) s -= S[i * n + k] * B[k * m + c];
      B[i * m + c] = s / S[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
      double s = B[i * m + c];
      for (int k = i + 1; k < n; ++k) s -= S[k * n + i] * B[k * m + c];
      B[i * m + c] = s / S[i * n + i];
    }
  }
}

inline void adjoint(const SE3& X, double* Ad /*6x6*/) {  // twist order (w, v)
  Mat3 pR = matmul(hat(X.p), X.R);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      Ad[i * 6 + j] = X.R.m[3 * i + j];
      Ad[i * 6 + (j + 3)] = 0;
      Ad[(i + 3) * 6 + j] = pR.m[3 * i + j];
      Ad[(i + 3) * 6 + (j + 3)] = X.R.m[3 * i + j];
    }
}

}  // namespace l2detail

class Se3Ekf {
 public:
  SE3 X{eye(), {0, 0, 0}};
  Twist xi{{0, 0, 0}, {0, 0, 0}};
  double P[12 * 12] = {};

  double last_nis = 0;

  void init(double p0_pose, double p0_twist) {
    for (int i = 0; i < 144; ++i) P[i] = 0;
    for (int i = 0; i < 6; ++i) P[i * 12 + i] = p0_pose;
    for (int i = 6; i < 12; ++i) P[i * 12 + i] = p0_twist;
  }

  void predict(double dt, double q_pose, double q_twist) {
    Twist step{scale(xi.w, dt), scale(xi.v, dt)};
    X = se3_mul(X, se3_exp(step));
    // F = [Ad_Exp(-xi dt), dt*I; 0, I]  (O(dt^2) linearization, fine at 1 kHz)
    Twist neg{scale(xi.w, -dt), scale(xi.v, -dt)};
    SE3 E = se3_exp(neg);
    double Ad[36];
    l2detail::adjoint(E, Ad);
    double F[144] = {};
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) F[i * 12 + j] = Ad[i * 6 + j];
    for (int i = 0; i < 6; ++i) F[i * 12 + (i + 6)] = dt;
    for (int i = 6; i < 12; ++i) F[i * 12 + i] = 1.0;
    double FP[144], FPFt[144];
    l2detail::mm(F, P, FP, 12, 12, 12);
    // FPFt = FP * F^T
    for (int i = 0; i < 12; ++i)
      for (int j = 0; j < 12; ++j) {
        double s = 0;
        for (int k = 0; k < 12; ++k) s += FP[i * 12 + k] * F[j * 12 + k];
        FPFt[i * 12 + j] = s;
      }
    for (int i = 0; i < 144; ++i) P[i] = FPFt[i];
    for (int i = 0; i < 6; ++i) P[i * 12 + i] += q_pose * dt;
    for (int i = 6; i < 12; ++i) P[i * 12 + i] += q_twist * dt;
  }

  // pose observation Z = X * Exp(n), n ~ N(0, rn * I6)
  void update(const SE3& Z, double rn) {
    Twist nu_t = se3_log(se3_mul(se3_inv(X), Z));
    double nu[6] = {nu_t.w.x, nu_t.w.y, nu_t.w.z, nu_t.v.x, nu_t.v.y, nu_t.v.z};
    std::vector<double> S(36, 0);
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) S[i * 6 + j] = P[i * 12 + j] + (i == j ? rn : 0);
    // NIS = nu^T S^-1 nu
    double Sinv_nu[6];
    for (int i = 0; i < 6; ++i) Sinv_nu[i] = nu[i];
    l2detail::chol_solve(S, Sinv_nu, 6, 1);
    last_nis = 0;
    for (int i = 0; i < 6; ++i) last_nis += nu[i] * Sinv_nu[i];
    // K = P H^T S^-1  (H = [I6 0]); solve S K^T = H P
    double Kt[6 * 12];
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 12; ++j) Kt[i * 12 + j] = P[i * 12 + j];  // (HP)_ij = P_ij
    l2detail::chol_solve(S, Kt, 6, 12);
    double K[12 * 6];
    for (int i = 0; i < 12; ++i)
      for (int j = 0; j < 6; ++j) K[i * 6 + j] = Kt[j * 12 + i];
    double d[12];
    for (int i = 0; i < 12; ++i) {
      d[i] = 0;
      for (int j = 0; j < 6; ++j) d[i] += K[i * 6 + j] * nu[j];
    }
    Twist dp{{d[0], d[1], d[2]}, {d[3], d[4], d[5]}};
    X = se3_mul(X, se3_exp(dp));
    xi.w = add(xi.w, {d[6], d[7], d[8]});
    xi.v = add(xi.v, {d[9], d[10], d[11]});
    // Joseph form: P = (I-KH) P (I-KH)^T + K Rn K^T   (fp64 policy §7.5)
    double IKH[144] = {};
    for (int i = 0; i < 12; ++i) IKH[i * 12 + i] = 1.0;
    for (int i = 0; i < 12; ++i)
      for (int j = 0; j < 6; ++j) IKH[i * 12 + j] -= K[i * 6 + j];
    double T1[144], T2[144];
    l2detail::mm(IKH, P, T1, 12, 12, 12);
    for (int i = 0; i < 12; ++i)
      for (int j = 0; j < 12; ++j) {
        double s = 0;
        for (int k = 0; k < 12; ++k) s += T1[i * 12 + k] * IKH[j * 12 + k];
        T2[i * 12 + j] = s;
      }
    for (int i = 0; i < 12; ++i)
      for (int j = 0; j < 12; ++j) {
        double s = 0;
        for (int k = 0; k < 6; ++k) s += K[i * 6 + k] * K[j * 6 + k];
        P[i * 12 + j] = T2[i * 12 + j] + rn * s;
      }
  }
};

// External-force residual, gravity/Coriolis-free reference plant p = M qdot (Eq. 5.9).
class MomentumObserver {
 public:
  void init(const std::vector<double>& M_diag, double gain) {
    M_ = M_diag;
    K_ = gain;
    n_ = static_cast<int>(M_diag.size());
    integ_.assign(n_, 0);
    r_.assign(n_, 0);
  }
  // tau: commanded torque; qdot: measured velocity
  const std::vector<double>& step(const double* tau, const double* qdot, double dt) {
    for (int i = 0; i < n_; ++i) {
      integ_[i] += (tau[i] + r_[i]) * dt;
      r_[i] = K_ * (M_[i] * qdot[i] - integ_[i]);
    }
    return r_;
  }

 private:
  std::vector<double> M_, integ_, r_;
  double K_ = 0;
  int n_ = 0;
};

// Page's CUSUM on a scalar stream (Eq. 5.11). Calibrate (mu0, sigma) on a known
// contact-free window, then monitor.
class Cusum {
 public:
  void calibrate_sample(double x) { cal_.push_back(x); }
  void finish_calibration(double delta_sigmas = 5.0, double h = 10.0) {
    double m = 0, v = 0;
    for (double x : cal_) m += x;
    m /= double(cal_.size());
    for (double x : cal_) v += (x - m) * (x - m);
    mu0_ = m;
    sigma_ = std::sqrt(v / double(cal_.size())) + 1e-12;
    delta_ = delta_sigmas * sigma_;
    h_ = h;
    g_ = 0;
  }
  bool step(double x) {
    g_ = std::fmax(0.0, g_ + (x - mu0_ - 0.5 * delta_) / sigma_);
    return g_ > h_;
  }
  void reset() { g_ = 0; }

 private:
  std::vector<double> cal_;
  double mu0_ = 0, sigma_ = 1, delta_ = 0, h_ = 10, g_ = 0;
};

// Screw-axis regression for articulation detection (Eq. 5.10): fit a common unit
// screw to a set of relative motions {DX_k}. Revolute iff pitch ~ 0 with rotation,
// prismatic iff no rotation; high residual => free body (no single-DOF joint).
struct ScrewFit {
  enum Type { Revolute, Prismatic, Free } type;
  Vec3 dir;        // rotation axis (revolute) or translation direction (prismatic)
  Vec3 point;      // perpendicular foot of the axis (revolute only)
  double pitch;    // m per rad (revolute)
  double residual; // rms orthogonal component, fraction of motion magnitude
};

inline ScrewFit fit_screw(const std::vector<SE3>& rel_motions,
                          double residual_tol = 0.05, double w_ratio = 1e-2) {
  // stack xi_k = Log(DX_k) in R^6; dominant eigenvector of sum xi xi^T is the screw
  double S[36] = {};
  double wmag = 0, vmag = 0;
  int n = 0;
  for (const auto& X : rel_motions) {
    Twist t = se3_log(X);
    double xi[6] = {t.w.x, t.w.y, t.w.z, t.v.x, t.v.y, t.v.z};
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) S[i * 6 + j] += xi[i] * xi[j];
    wmag += norm(t.w);
    vmag += norm(t.v);
    ++n;
  }
  wmag /= n; vmag /= n;
  // deterministic power iteration for the dominant eigenvector
  double u[6] = {1, 1, 1, 1, 1, 1};
  for (int it = 0; it < 100; ++it) {
    double y[6] = {};
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) y[i] += S[i * 6 + j] * u[j];
    double nn = 0;
    for (int i = 0; i < 6; ++i) nn += y[i] * y[i];
    nn = std::sqrt(nn) + 1e-300;
    for (int i = 0; i < 6; ++i) u[i] = y[i] / nn;
  }
  if (u[0] + u[1] + u[2] + u[3] + u[4] + u[5] < 0)  // deterministic sign
    for (double& x : u) x = -x;
  // residual: rms component of each xi orthogonal to the fitted screw direction
  double res = 0, tot = 0;
  for (const auto& X : rel_motions) {
    Twist t = se3_log(X);
    double xi[6] = {t.w.x, t.w.y, t.w.z, t.v.x, t.v.y, t.v.z};
    double proj = 0, nn = 0;
    for (int i = 0; i < 6; ++i) { proj += xi[i] * u[i]; nn += xi[i] * xi[i]; }
    res += nn - proj * proj;
    tot += nn;
  }
  ScrewFit f{};
  f.residual = std::sqrt(res / (tot + 1e-300));
  Vec3 w{u[0], u[1], u[2]}, v{u[3], u[4], u[5]};
  if (f.residual > residual_tol) { f.type = ScrewFit::Free; return f; }
  // prismatic when rotation is negligible RELATIVE to translation (absolute floors
  // misclassify under measurement noise)
  if (norm(w) < w_ratio * norm(v)) {
    f.type = ScrewFit::Prismatic;
    f.dir = scale(v, 1.0 / (norm(v) + 1e-300));
    return f;
  }
  double nw = norm(w);
  f.type = ScrewFit::Revolute;
  f.dir = scale(w, 1.0 / nw);
  f.pitch = dot(w, v) / (nw * nw);
  Vec3 v_perp = add(v, scale(f.dir, -dot(f.dir, v)));       // remove pitch component
  f.point = cross(f.dir, scale(v_perp, 1.0 / nw));          // u x v/|w| = axis foot
  return f;
}

}  // namespace usk
