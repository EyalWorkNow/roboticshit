// Wk-2 kill criterion (USK_SPEC.md §11): Log/Exp round-trip error < 1e-12 incl. theta≈pi.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/philox.h"
#include "usk/se3.h"

using namespace usk;

static double rot_err(const Mat3& A, const Mat3& B) {
  double e = 0;
  for (int i = 0; i < 9; ++i) e = std::fmax(e, std::fabs(A.m[i] - B.m[i]));
  return e;
}

static double twist_err(const Twist& a, const Twist& b) {
  Vec3 dw = add(a.w, scale(b.w, -1.0)), dv = add(a.v, scale(b.v, -1.0));
  return std::fmax(norm(dw), norm(dv));
}

static Vec3 rand_unit(Rng& rng) {
  // deterministic rejection-free: normalize a cube sample away from 0
  Vec3 u{rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)};
  double n = norm(u);
  if (n < 1e-3) u = {1, 0, 0}, n = 1;
  return scale(u, 1.0 / n);
}

int main() {
  Rng rng(20260824);
  const double TOL = 1e-12;
  double worst = 0;

  // 1) twist -> Exp -> Log round-trip across the whole theta range incl. near 0 and near pi
  const double thetas[] = {0.0, 1e-15, 1e-9, 1e-5, 1e-3, 0.1, 1.0, 2.0, 3.0, 3.14,
                           3.14159265358979323846 - 1e-6, 3.14159265358979323846 - 1e-9, 3.14159265358979323846 - 1e-12};
  for (double th : thetas) {
    for (int i = 0; i < 200; ++i) {
      Twist xi{scale(rand_unit(rng), th),
               {rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)}};
      Twist back = se3_log(se3_exp(xi));
      worst = std::fmax(worst, twist_err(xi, back));
    }
  }
  std::printf("twist round-trip worst err: %.3e\n", worst);
  assert(worst < TOL);

  // 2) exactly theta = pi: axis sign is ambiguous, so test Exp(Log(X)) == X instead
  double worst_pi = 0;
  for (int i = 0; i < 500; ++i) {
    Mat3 R = so3_exp(scale(rand_unit(rng), 3.14159265358979323846));
    Mat3 R2 = so3_exp(so3_log(R));
    worst_pi = std::fmax(worst_pi, rot_err(R, R2));
  }
  std::printf("theta=pi Exp(Log(R)) worst err: %.3e\n", worst_pi);
  assert(worst_pi < TOL);

  // 3) group ops: X * X^-1 = I
  double worst_inv = 0;
  for (int i = 0; i < 500; ++i) {
    Twist xi{scale(rand_unit(rng), rng.uniform(0, 3.1)),
             {rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)}};
    SE3 X = se3_exp(xi);
    SE3 I = se3_mul(X, se3_inv(X));
    worst_inv = std::fmax(worst_inv, rot_err(I.R, eye()));
    worst_inv = std::fmax(worst_inv, norm(I.p));
  }
  std::printf("X*X^-1 worst err: %.3e\n", worst_inv);
  assert(worst_inv < TOL);

  // 4) determinism: whole test is a pure function of the seed; hash the stream position
  std::printf("rng counter at end: %llu\n", static_cast<unsigned long long>(rng.idx));

  std::puts("test_se3: OK");
  return 0;
}
