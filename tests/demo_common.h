#pragma once
// Shared scripted pick-and-place demonstration for L4-L7 tests.
#include "usk/l4_invariants.h"
#include "usk/philox.h"
#include "usk/se3.h"

namespace demo {
using namespace usk;

inline SE3 minjerk(const SE3& A, const SE3& B, double tau) {
  double s = tau * tau * tau * (10 - 15 * tau + 6 * tau * tau);
  Twist d = se3_log(se3_mul(se3_inv(A), B));
  return se3_mul(A, se3_exp({scale(d.w, s), scale(d.v, s)}));
}

struct Scene {
  SE3 obj0{so3_exp({0, 0, 0.3}), {0.5, 0.2, 0.1}};
  SE3 obj1{so3_exp({0, 0, -0.5}), {-0.3, 0.6, 0.15}};
  SE3 grasp_off{so3_exp({0.1, 0, 0}), {0, 0, 0.05}};     // EE rel obj0 at grasp
  SE3 place_off{so3_exp({0, 0, 0.2}), {0.05, 0, 0.12}};  // obj0 rel obj1 at place
  SE3 ee_start{eye(), {0, 0, 0.5}};
  SE3 ee_end{eye(), {0, 0.3, 0.6}};
};

inline DemoTrace make_demo(const Scene& sc, uint64_t seed = 31337) {
  const double dt = 0.01;
  const int T_REACH = 200, T_CARRY = 200, T_RETREAT = 150;
  SE3 ee_grasp = se3_mul(sc.obj0, sc.grasp_off);
  SE3 obj0_place = se3_mul(sc.obj1, sc.place_off);
  SE3 ee_place = se3_mul(obj0_place, sc.grasp_off);

  DemoTrace d;
  d.dt = dt;
  d.obj.resize(2);
  d.contact_frames = {{FRAME_EE, frame_obj(0)}, {frame_obj(0), frame_obj(1)}};
  Rng rng(seed);
  auto jit = [&](const SE3& X) {
    double s = 1e-5;
    Twist n{{rng.uniform(-s, s), rng.uniform(-s, s), rng.uniform(-s, s)},
            {rng.uniform(-s, s), rng.uniform(-s, s), rng.uniform(-s, s)}};
    return se3_mul(X, se3_exp(n));
  };
  for (int t = 0; t < T_REACH + T_CARRY + T_RETREAT; ++t) {
    SE3 ee, o0;
    uint32_t mask;
    if (t < T_REACH) {
      ee = minjerk(sc.ee_start, ee_grasp, double(t) / (T_REACH - 1));
      o0 = sc.obj0;
      mask = 0;
    } else if (t < T_REACH + T_CARRY) {
      ee = minjerk(ee_grasp, ee_place, double(t - T_REACH) / (T_CARRY - 1));
      o0 = se3_mul(ee, se3_inv(sc.grasp_off));
      mask = 0b01;
    } else {
      ee = minjerk(ee_place, sc.ee_end, double(t - T_REACH - T_CARRY) / (T_RETREAT - 1));
      o0 = obj0_place;
      mask = 0b10;
    }
    d.ee.push_back(jit(ee));
    d.obj[0].push_back(jit(o0));
    d.obj[1].push_back(jit(sc.obj1));
    d.contacts.push_back(mask);
  }
  return d;
}

}  // namespace demo
