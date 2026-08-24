#pragma once
// SE(3)/SO(3) fp64 Exp/Log with explicit small-angle series and a Shepperd-quaternion
// route for Log so theta≈pi is uniformly accurate. USK_SPEC.md §5.1, §7.5.
// Precision policy: fp64 only. Wk-2 gate: round-trip error < 1e-12 incl. theta≈pi.
#include <cmath>

#include "usk/philox.h"  // for USK_HD

namespace usk {

struct Vec3 { double x, y, z; };
struct Mat3 { double m[9]; };  // row-major
struct SE3  { Mat3 R; Vec3 p; };
struct Twist { Vec3 w, v; };   // se(3): angular, linear

USK_HD inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
USK_HD inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
USK_HD inline Vec3 add(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
USK_HD inline Vec3 scale(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
USK_HD inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

USK_HD inline Mat3 eye() { return {{1, 0, 0, 0, 1, 0, 0, 0, 1}}; }

USK_HD inline Mat3 matmul(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += A.m[3 * i + k] * B.m[3 * k + j];
      C.m[3 * i + j] = s;
    }
  return C;
}

USK_HD inline Vec3 matvec(const Mat3& A, const Vec3& v) {
  return {A.m[0] * v.x + A.m[1] * v.y + A.m[2] * v.z,
          A.m[3] * v.x + A.m[4] * v.y + A.m[5] * v.z,
          A.m[6] * v.x + A.m[7] * v.y + A.m[8] * v.z};
}

USK_HD inline Mat3 transpose(const Mat3& A) {
  return {{A.m[0], A.m[3], A.m[6], A.m[1], A.m[4], A.m[7], A.m[2], A.m[5], A.m[8]}};
}

USK_HD inline Mat3 hat(const Vec3& w) {
  return {{0, -w.z, w.y, w.z, 0, -w.x, -w.y, w.x, 0}};
}

// --- rotation coefficient functions with series branches (theta < 1e-4) -------------
// A = sin(t)/t, B = (1-cos(t))/t^2, C = (t-sin(t))/t^3, D = 1/t^2 - (1+cos t)/(2 t sin t)
namespace se3c {
USK_HD inline double A(double t) {
  if (t < 1e-4) { double t2 = t * t; return 1.0 - t2 / 6.0 + t2 * t2 / 120.0; }
  return std::sin(t) / t;
}
USK_HD inline double B(double t) {
  if (t < 1e-4) { double t2 = t * t; return 0.5 - t2 / 24.0 + t2 * t2 / 720.0; }
  return (1.0 - std::cos(t)) / (t * t);
}
USK_HD inline double C(double t) {
  if (t < 1e-4) { double t2 = t * t; return 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0; }
  return (t - std::sin(t)) / (t * t * t);
}
USK_HD inline double D(double t) {
  // 1/t^2 - (1+cos t)/(2 t sin t) rewritten as 1/t^2 - cot(t/2)/(2t): the naive form
  // cancels catastrophically near pi (1+cos t ~ 0). Series near 0.
  if (t < 1e-4) { double t2 = t * t; return 1.0 / 12.0 + t2 / 720.0 + t2 * t2 / 30240.0; }
  double h = 0.5 * t;
  return 1.0 / (t * t) - std::cos(h) / (2.0 * t * std::sin(h));
}
}  // namespace se3c

USK_HD inline Mat3 so3_exp(const Vec3& w) {
  double t = norm(w);
  Mat3 W = hat(w), W2 = matmul(W, W);
  double a = se3c::A(t), b = se3c::B(t);
  Mat3 R = eye();
  for (int i = 0; i < 9; ++i) R.m[i] += a * W.m[i] + b * W2.m[i];
  return R;
}

// Shepperd's method: R -> quaternion (qw, qv), stable in every branch.
USK_HD inline void rot_to_quat(const Mat3& R, double& qw, Vec3& qv) {
  const double* m = R.m;
  double tr = m[0] + m[4] + m[8];
  if (tr > 0) {
    double s = std::sqrt(tr + 1.0) * 2.0;
    qw = 0.25 * s;
    qv = {(m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s};
  } else if (m[0] >= m[4] && m[0] >= m[8]) {
    double s = std::sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0;
    qw = (m[7] - m[5]) / s;
    qv = {0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s};
  } else if (m[4] >= m[8]) {
    double s = std::sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0;
    qw = (m[2] - m[6]) / s;
    qv = {(m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s};
  } else {
    double s = std::sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0;
    qw = (m[3] - m[1]) / s;
    qv = {(m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s};
  }
  // canonical sign: qw >= 0 => theta in [0, pi]; at exactly pi (qw==0) fix sign by
  // first nonzero component positive (deterministic convention, USK_SPEC.md §5.1)
  if (qw < 0) { qw = -qw; qv = scale(qv, -1.0); }
  if (qw == 0.0) {
    double lead = (qv.x != 0.0) ? qv.x : (qv.y != 0.0 ? qv.y : qv.z);
    if (lead < 0) qv = scale(qv, -1.0);
  }
}

USK_HD inline Vec3 so3_log(const Mat3& R) {
  double qw; Vec3 qv;
  rot_to_quat(R, qw, qv);
  double nv = norm(qv);
  double t = 2.0 * std::atan2(nv, qw);
  double k;  // t / nv, with nv->0 series: 2/qw * (1 + nv^2/(3 qw^2) ...) -> use atan series
  if (nv < 1e-9) {
    k = 2.0 / (qw > 0 ? qw : 1.0);  // theta ~ 0
  } else {
    k = t / nv;
  }
  return scale(qv, k);
}

USK_HD inline SE3 se3_exp(const Twist& xi) {
  double t = norm(xi.w);
  Mat3 W = hat(xi.w), W2 = matmul(W, W);
  Mat3 V = eye();
  double b = se3c::B(t), c = se3c::C(t);
  for (int i = 0; i < 9; ++i) V.m[i] += b * W.m[i] + c * W2.m[i];
  return {so3_exp(xi.w), matvec(V, xi.v)};
}

USK_HD inline Twist se3_log(const SE3& X) {
  Vec3 w = so3_log(X.R);
  double t = norm(w);
  Mat3 W = hat(w), W2 = matmul(W, W);
  Mat3 Vinv = eye();
  double d = se3c::D(t);
  for (int i = 0; i < 9; ++i) Vinv.m[i] += -0.5 * W.m[i] + d * W2.m[i];
  return {w, matvec(Vinv, X.p)};
}

USK_HD inline SE3 se3_mul(const SE3& A, const SE3& B) {
  return {matmul(A.R, B.R), add(matvec(A.R, B.p), A.p)};
}

USK_HD inline SE3 se3_inv(const SE3& X) {
  Mat3 Rt = transpose(X.R);
  return {Rt, scale(matvec(Rt, X.p), -1.0)};
}

}  // namespace usk
