// Wk-8 kill criterion (USK_SPEC.md §11): FIRST END-TO-END ONE-SHOT PICK-PLACE.
// One demonstration -> L4 invariants -> L5 facts -> L6 program -> L7 execution in a
// scene where BOTH objects moved (SE(3) perturbation): task must complete at the new
// location with zero re-demonstration, plus why() audit, bit-exact replay, and a
// compile-time refusal when a required frame is missing (C2/C3/C5 slices on sim).
#include <cassert>
#include <cmath>
#include <cstdio>

#include "demo_common.h"
#include "usk/l5_ledger.h"
#include "usk/l6_compiler.h"
#include "usk/l7_exec.h"

using namespace usk;

int main() {
  // ---- one-shot acquisition ----
  demo::Scene sc;
  DemoTrace d = demo::make_demo(sc);
  auto segs = l4_segment(d);
  auto invs = l4_extract(d, segs);
  Ledger L;
  l5_ingest(L, invs, segs, /*episode=*/1);
  auto cr = l6_compile(L, 1, d.contact_frames, /*n_scene_objects=*/2);
  assert(cr.ok);
  assert(cr.program.segs.size() == 3);
  assert(cr.program.segs[0].grip == Grip::Close);
  assert(cr.program.segs[1].grip == Grip::Open);

  // ---- execution scene: both objects at NEW world poses ----
  auto make_world = [&]() {
    KinematicWorld W;
    W.ee = SE3{eye(), {0.1, -0.1, 0.4}};
    W.obj = {se3_mul(SE3{so3_exp({0, 0, -0.8}), {-0.4, -0.3, 0.2}}, SE3{eye(), {0, 0, 0}}),
             SE3{so3_exp({0, 0, 1.1}), {0.6, -0.5, 0.05}}};
    W.pairs = {{FRAME_EE, frame_obj(0), 0.0, true},
               {frame_obj(0), frame_obj(1), 0.16, false}};
    return W;
  };
  KinematicWorld W = make_world();
  ExecResult r = l7_execute(cr.program, W, L);
  std::printf("e2e: status=%d ticks=%d forks=%d\n", int(r.status), r.ticks, r.forks);
  assert(r.status == ExecResult::Success);

  // task truly done: obj0 sits at place_off relative to obj1 AT THE NEW LOCATION
  SE3 rel = se3_mul(se3_inv(W.obj[1]), W.obj[0]);
  Twist err = se3_log(se3_mul(se3_inv(sc.place_off), rel));
  double place_err = std::fmax(norm(err.w), norm(err.v));
  std::printf("placement error at new location: %.2e\n", place_err);
  assert(place_err < 2e-2);
  assert(W.grasped == -1);  // released

  // frame-relative generalization is real: new placement differs from demo's world pose
  Vec3 moved = add(W.obj[0].p, scale(se3_mul(sc.obj1, sc.place_off).p, -1.0));
  assert(norm(moved) > 0.5);

  // ---- why(): every tick maps to a licensing fact with a robustness value ----
  const Stamp* st = l7_why(r, r.ticks / 2);
  assert(st && st->terminal_fact != 0);
  assert(L.get(st->terminal_fact).kind == InvKind::TerminalRelPose);

  // ---- replay: identical scene + program => bit-identical command stream ----
  KinematicWorld W2 = make_world();
  Ledger L2;
  l5_ingest(L2, invs, segs, 1);
  auto cr2 = l6_compile(L2, 1, d.contact_frames, 2);
  ExecResult r2 = l7_execute(cr2.program, W2, L2);
  std::printf("cmd hashes: %llx vs %llx\n",
              (unsigned long long)r.cmd_hash, (unsigned long long)r2.cmd_hash);
  assert(r2.cmd_hash == r.cmd_hash && r2.ticks == r.ticks);

  // ---- precondition refusal: scene missing obj1 => named refusal, no attempt ----
  KinematicWorld W3 = make_world();
  W3.obj.pop_back();
  ExecResult r3 = l7_execute(cr.program, W3, L);
  assert(r3.status == ExecResult::Refused);
  std::printf("refusal: %s\n", r3.reason.c_str());
  assert(r3.reason.find("obj1") != std::string::npos);
  assert(r3.ticks == 0);  // refused means REFUSED: zero motion

  std::puts("test_e2e_oneshot: OK");
  return 0;
}
