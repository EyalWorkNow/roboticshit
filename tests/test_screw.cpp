// Wk-12 gate (USK_SPEC.md §11, Eq. 5.10): screw-axis regression classifies revolute /
// prismatic / free-body motion and recovers axis geometry — the articulation detector
// behind door/drawer tasks. Wrong-model demotion (free body) must fire on high residual.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/l2_geometry.h"
#include "usk/philox.h"

using namespace usk;

int main() {
  Rng rng(777);
  auto g = [&]() { return rng.uniform(-1, 1); };

  // ---- revolute joint: axis dir u through point p, small noise ----
  Vec3 u{0.2, -0.5, 0.8};
  u = scale(u, 1.0 / norm(u));
  Vec3 p{0.4, 0.1, -0.3};
  std::vector<SE3> motions;
  for (int k = 0; k < 40; ++k) {
    double th = rng.uniform(0.05, 0.6);
    Twist xi{scale(u, th), scale(cross(p, u), th)};  // v = -u x p = p x u... sign: v = -w x p? screw through p: v = p x w
    SE3 X = se3_exp(xi);
    Twist n{{1e-4 * g(), 1e-4 * g(), 1e-4 * g()}, {1e-4 * g(), 1e-4 * g(), 1e-4 * g()}};
    motions.push_back(se3_mul(X, se3_exp(n)));
  }
  ScrewFit f = fit_screw(motions);
  assert(f.type == ScrewFit::Revolute);
  double dir_err = 1.0 - std::fabs(dot(f.dir, u));
  // recovered point is the perpendicular foot; compare to p's perpendicular part
  Vec3 p_perp = add(p, scale(u, -dot(u, p)));
  Vec3 dp = add(f.point, scale(p_perp, -1.0));
  std::printf("revolute: dir_err %.2e, point_err %.2e, pitch %.2e, residual %.2e\n",
              dir_err, norm(dp), std::fabs(f.pitch), f.residual);
  assert(dir_err < 1e-6 && norm(dp) < 1e-2 && std::fabs(f.pitch) < 1e-2);

  // ---- prismatic joint: pure translation along a fixed direction ----
  Vec3 t{0.6, 0.3, -0.2};
  t = scale(t, 1.0 / norm(t));
  std::vector<SE3> pm;
  for (int k = 0; k < 40; ++k) {
    double s = rng.uniform(0.02, 0.5);
    pm.push_back(se3_exp({{1e-5 * g(), 1e-5 * g(), 1e-5 * g()}, scale(t, s)}));
  }
  ScrewFit fp = fit_screw(pm);
  assert(fp.type == ScrewFit::Prismatic);
  std::printf("prismatic: dir_err %.2e\n", 1.0 - std::fabs(dot(fp.dir, t)));
  assert(1.0 - std::fabs(dot(fp.dir, t)) < 1e-4);

  // ---- free body: unstructured motions => demoted, never forced into a joint ----
  std::vector<SE3> fm;
  for (int k = 0; k < 40; ++k)
    fm.push_back(se3_exp({{0.3 * g(), 0.3 * g(), 0.3 * g()},
                          {0.3 * g(), 0.3 * g(), 0.3 * g()}}));
  ScrewFit ff = fit_screw(fm);
  std::printf("free: residual %.3f\n", ff.residual);
  assert(ff.type == ScrewFit::Free);

  std::puts("test_screw: OK");
  return 0;
}
