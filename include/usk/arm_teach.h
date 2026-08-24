#pragma once
// Teach-by-dragging bridge (USK_SPEC.md C3 on the articulated arm).
// A demonstration is the operator DRAGGING a ghost hand through the task while
// toggling the gripper. The planar scene is embedded into the REAL USK pipeline:
// DemoTrace (SE3, identity rotations) -> l4_segment/l4_extract (frame selection,
// sibling ambiguity) -> l5_ingest -> l6_compile -> ArmLab program mode executes
// the compiled facts on the torque-driven arm, generalizing to relocated scenes.
// Frames: 0=world, 1=EE(hand), 2..5=objects, 6=platform.
#include "usk/arm_lab.h"
#include "usk/l4_invariants.h"

namespace usk {

inline SE3 planar_se3(Vec2 p) { return SE3{eye(), {p.x, 0.0, p.z}}; }

struct TeachRecorder {
  DemoTrace d;

  TeachRecorder() {
    d.dt = 0.01;
    d.obj.resize(5);  // 4 objects + platform as frame 6
    for (int k = 0; k < 4; ++k) d.contact_frames.push_back({FRAME_EE, 2 + k});  // grip
    for (int k = 0; k < 4; ++k) d.contact_frames.push_back({2 + k, 6});         // on platform
    for (int i = 0; i < 4; ++i)                                                  // i stacked on j
      for (int j = 0; j < 4; ++j)
        if (i != j) d.contact_frames.push_back({2 + i, 2 + j});
  }

  static bool touch_platform(const ArmLab& L, int k) {
    const auto& o = L.objs[k];
    return std::fabs(o.p.x - L.platform.x) < L.platform.w / 2 &&
           std::fabs(o.p.z - (L.platform.h + o.size / 2)) < 0.04;
  }
  static bool touch_stack(const ArmLab& L, int top, int bot) {
    const auto& a = L.objs[top], &b = L.objs[bot];
    return std::fabs(a.p.x - b.p.x) < 0.08 &&
           std::fabs(a.p.z - (b.p.z + b.size / 2 + a.size / 2)) < 0.04;
  }

  void record(const ArmLab& L, Vec2 hand, int held) {
    d.ee.push_back(planar_se3(hand));
    for (int k = 0; k < 4; ++k) d.obj[k].push_back(planar_se3(L.objs[k].p));
    d.obj[4].push_back(planar_se3({L.platform.x, L.platform.h}));
    uint32_t m = 0;
    if (held >= 0) m |= 1u << held;
    for (int k = 0; k < 4; ++k)
      if (touch_platform(L, k)) m |= 1u << (4 + k);
    int bit = 8;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        if (i == j) continue;
        if (touch_stack(L, i, j)) m |= 1u << bit;
        ++bit;
      }
    d.contacts.push_back(m);
  }
};

// Scripted ghost hand for gates (the browser lab drives this with the mouse).
struct GhostHand {
  Vec2 p;
  int held = -1;
  ArmLab* L;
  TeachRecorder* R;

  void settle_held_as(Vec2 hp) {
    if (held >= 0) { L->objs[held].p = {hp.x, hp.z - 0.02}; }
  }
  // min-jerk move + record at 100 Hz
  void move_to(Vec2 to, double seconds) {
    Vec2 from = p;
    int n = static_cast<int>(seconds / R->d.dt);
    for (int i = 1; i <= n; ++i) {
      double tau = double(i) / n, s2 = tau * tau * tau * (10 - 15 * tau + 6 * tau * tau);
      p = {from.x + (to.x - from.x) * s2, from.z + (to.z - from.z) * s2};
      settle_held_as(p);
      R->record(*L, p, held);
    }
  }
  void hold(double seconds) {
    int n = static_cast<int>(seconds / R->d.dt);
    for (int i = 0; i < n; ++i) R->record(*L, p, held);
  }
  void grip(int k) {
    held = k;
    L->objs[k].state = LabObject::Held;
    settle_held_as(p);
  }
  void release() {
    if (held < 0) return;
    auto& o = L->objs[held];
    o.state = LabObject::Rest;   // placed (teach places, never drops)
    held = -1;
  }
};

struct TaughtTask {
  Ledger ledger;
  CompileResult compiled;
  std::vector<std::pair<int, int>> pairs;
};

// run the real pipeline on a recorded demonstration
inline TaughtTask teach_compile(const TeachRecorder& R, int episode = 1) {
  TaughtTask T;
  T.pairs = R.d.contact_frames;
  auto segs = l4_segment(R.d);
  auto invs = l4_extract(R.d, segs);
  l5_ingest(T.ledger, invs, segs, episode);
  T.compiled = l6_compile(T.ledger, episode, R.d.contact_frames, /*n_scene_objects=*/5);
  return T;
}

}  // namespace usk
