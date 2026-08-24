// Wk-7 gate (USK_SPEC.md §11): segmentation of a scripted pick-and-place demo matches
// the script; frame selection picks contact/object frames per the preference order;
// single-demo ambiguity is RECORDED as siblings, never silently resolved.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/l4_invariants.h"
#include "usk/philox.h"
#include "usk/se3.h"

using namespace usk;

// geodesic min-jerk interpolation A -> B (ends at zero velocity => natural speed cut)
static SE3 minjerk(const SE3& A, const SE3& B, double tau) {
  double s = tau * tau * tau * (10 - 15 * tau + 6 * tau * tau);
  Twist d = se3_log(se3_mul(se3_inv(A), B));
  return se3_mul(A, se3_exp({scale(d.w, s), scale(d.v, s)}));
}

int main() {
  // scripted demo, 100 Hz: reach to obj0 (grasp), carry to a pose on obj1 (place +
  // release), retreat. obj1 static throughout; obj0 static then carried.
  const double dt = 0.01;
  const int T_REACH = 200, T_CARRY = 200, T_RETREAT = 150;
  const int T = T_REACH + T_CARRY + T_RETREAT;

  SE3 obj0_0{so3_exp({0, 0, 0.3}), {0.5, 0.2, 0.1}};
  SE3 obj1_0{so3_exp({0, 0, -0.5}), {-0.3, 0.6, 0.15}};
  SE3 grasp_off{so3_exp({0.1, 0, 0}), {0, 0, 0.05}};       // EE rel obj0 at grasp
  SE3 place_off{so3_exp({0, 0, 0.2}), {0.05, 0, 0.12}};    // obj0 rel obj1 at place
  SE3 ee_start{eye(), {0, 0, 0.5}};
  SE3 ee_grasp = se3_mul(obj0_0, grasp_off);
  SE3 obj0_place = se3_mul(obj1_0, place_off);
  SE3 ee_place = se3_mul(obj0_place, grasp_off);
  SE3 ee_end{eye(), {0, 0.3, 0.6}};

  DemoTrace d;
  d.dt = dt;
  d.obj.resize(2);
  d.contact_frames = {{FRAME_EE, frame_obj(0)}, {frame_obj(0), frame_obj(1)}};
  Rng rng(31337);
  auto jitter = [&](const SE3& X) {  // tiny sensor noise
    double s = 1e-5;
    Twist n{{rng.uniform(-s, s), rng.uniform(-s, s), rng.uniform(-s, s)},
            {rng.uniform(-s, s), rng.uniform(-s, s), rng.uniform(-s, s)}};
    return se3_mul(X, se3_exp(n));
  };
  for (int t = 0; t < T; ++t) {
    SE3 ee, o0;
    uint32_t mask;
    if (t < T_REACH) {
      ee = minjerk(ee_start, ee_grasp, double(t) / (T_REACH - 1));
      o0 = obj0_0;
      mask = 0;
    } else if (t < T_REACH + T_CARRY) {
      ee = minjerk(ee_grasp, ee_place, double(t - T_REACH) / (T_CARRY - 1));
      o0 = se3_mul(ee, se3_inv(grasp_off));  // rigidly grasped
      mask = 0b01;                           // EE~obj0
    } else {
      ee = minjerk(ee_place, ee_end, double(t - T_REACH - T_CARRY) / (T_RETREAT - 1));
      o0 = obj0_place;
      mask = 0b10;                           // obj0~obj1 (released, resting)
    }
    d.ee.push_back(jitter(ee));
    d.obj[0].push_back(jitter(o0));
    d.obj[1].push_back(jitter(obj1_0));
    d.contacts.push_back(mask);
  }

  // --- segmentation matches the script ---
  auto segs = l4_segment(d);
  std::printf("segments:");
  for (auto& s : segs) std::printf(" [%d,%d)m%u", s.t0, s.t1, s.contacts_at_end);
  std::printf("\n");
  assert(segs.size() == 3);
  assert(std::abs(segs[0].t1 - T_REACH) <= 2);
  assert(std::abs(segs[1].t1 - (T_REACH + T_CARRY)) <= 2);
  assert(segs[0].contacts_at_end == 0b01);  // grasp contact made at reach's end
  assert(segs[1].contacts_at_end == 0b10);  // place contact made at carry's end

  auto invs = l4_extract(d, segs);
  auto find_inv = [&](InvKind k, int seg, int subj) -> const Invariant* {
    for (auto& i : invs)
      if (i.kind == k && i.segment == seg && i.subject == subj) return &i;
    return nullptr;
  };
  auto pose_close = [](const SE3& A, const SE3& B) {
    Twist e = se3_log(se3_mul(se3_inv(A), B));
    return std::fmax(norm(e.w), norm(e.v)) < 1e-3;
  };

  // --- seg 0 (reach): terminal frame = obj0 (contact preference), value = grasp offset;
  //     obj1 and world are stationary rel obj0 => must be recorded as sibling ambiguity
  const Invariant* t0 = find_inv(InvKind::TerminalRelPose, 0, FRAME_EE);
  assert(t0 && t0->frame == frame_obj(0));
  assert(pose_close(t0->value, grasp_off));
  assert(t0->siblings.size() == 2);  // obj1 + world: one demo cannot distinguish

  // --- seg 1 (carry): grasp detected as constancy invariant (obj0 constant rel EE),
  //     terminal frame = obj1 (contact at place), no world/obj0 sibling for obj1?
  //     obj0 MOVES rel obj1 during carry => not a sibling; world is static => sibling.
  const Invariant* g = find_inv(InvKind::ConstantRelPose, 1, frame_obj(0));
  assert(g && g->frame == FRAME_EE);
  assert(pose_close(g->value, se3_inv(grasp_off)));
  const Invariant* t1 = find_inv(InvKind::TerminalRelPose, 1, FRAME_EE);
  assert(t1 && t1->frame == frame_obj(1));
  assert(pose_close(t1->value, se3_mul(place_off, grasp_off)));
  bool has_world = false, has_obj0 = false;
  for (int s : t1->siblings) { has_world |= s == FRAME_WORLD; has_obj0 |= s == frame_obj(0); }
  assert(has_world && !has_obj0);

  // --- seg 2 (retreat): free space, no contact => object preference, ambiguity recorded
  const Invariant* t2 = find_inv(InvKind::TerminalRelPose, 2, FRAME_EE);
  assert(t2 && t2->frame == frame_obj(0));
  assert(!t2->siblings.empty());  // honest: nothing distinguishes the static frames

  std::printf("invariants: %zu total; grasp tol %.1e; reach-terminal siblings %zu\n",
              invs.size(), g->tol, t0->siblings.size());
  std::puts("test_l4_demo: OK");
  return 0;
}
