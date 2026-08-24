// FLAGSHIP GATE — one-shot task acquisition ON THE ARM (spec C3/C6-abstraction):
// a single dragged demonstration -> the real L4/L5/L6 pipeline -> the torque-driven
// arm repeats the task in a RELOCATED scene. Two structurally different tasks:
//   T1 "deliver": place obj0 on the platform  -> carry frame must be the PLATFORM
//   T2 "stack":   place obj1 on top of obj0   -> carry frame must be OBJ0
// The frame selection is the generalization: after re-scattering, T1 follows the
// platform wherever it went; T2 follows obj0. Nothing about either task is coded.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm_teach.h"

using namespace usk;
const double dt = 0.002;

static void calibrate(ArmLab& L) { while (L.mode == ArmLab::CAL) L.step(dt); }

static bool run_program(ArmLab& L, TaughtTask& T, double budget_s) {
  L.load_program(&T.ledger, &T.compiled.program, T.pairs);
  int n = static_cast<int>(budget_s / dt);
  for (int i = 0; i < n && !L.prog_done && !L.halted; ++i) L.step(dt);
  return L.prog_done && !L.halted;
}

int main() {
  // ---------------- T1: deliver obj0 to the platform ----------------
  TaughtTask T1;
  {
    ArmLab L(11);
    TeachRecorder R;
    GhostHand H{{0.0, 0.7}, -1, &L, &R};
    Vec2 o0 = L.objs[0].p;
    H.hold(0.3);
    H.move_to({o0.x, o0.z + 0.02}, 1.6);
    H.hold(0.3); H.grip(0);  H.hold(0.3);
    H.move_to({o0.x, 0.45}, 0.8);
    H.move_to({L.platform.x, 0.45}, 1.6);
    // lower until the placement contact is MADE while still holding, then release
    H.move_to({L.platform.x, L.platform.h + L.objs[0].size / 2 + 0.02}, 1.0);
    H.hold(0.3); H.release(); H.hold(0.3);
    H.move_to({0.0, 0.7}, 1.4);
    H.hold(0.3);
    T1 = teach_compile(R);
    assert(T1.compiled.ok);
    // audit the compiled structure: some segment closes on obj0, some segment's
    // terminal frame is the PLATFORM (frame 6) with an Open
    bool close_on_obj0 = false, carry_to_platform = false;
    for (const auto& S : T1.compiled.program.segs) {
      const Fact& f = T1.ledger.get(S.terminal_fact);
      if (S.grip == Grip::Close && f.frame == 2) close_on_obj0 = true;
      if (S.grip == Grip::Open && f.frame == 6) carry_to_platform = true;
    }
    std::printf("T1 compiled: %zu segs, close_on_obj0=%d carry_to_platform=%d\n",
                T1.compiled.program.segs.size(), close_on_obj0, carry_to_platform);
    assert(close_on_obj0 && carry_to_platform);
  }
  // execute in a RELOCATED scene (fresh lab, different seed => different layout)
  {
    ArmLab L(77);
    calibrate(L);
    Vec2 old_plat{L.platform.x, L.platform.h};
    bool ok = run_program(L, T1, 60);
    double err = std::hypot(L.objs[0].p.x - L.platform.x,
                            L.objs[0].p.z - (L.platform.h + L.objs[0].size / 2));
    std::printf("T1 exec: done=%d halted=%d placement err %.3f m (platform at %.2f)\n",
                ok, int(L.halted), err, L.platform.x);
    assert(ok);
    assert(err < 0.08);
    (void)old_plat;
  }

  // ---------------- T2: stack obj1 on top of obj0 ----------------
  TaughtTask T2;
  {
    ArmLab L(22);
    TeachRecorder R;
    GhostHand H{{0.0, 0.7}, -1, &L, &R};
    Vec2 o1 = L.objs[1].p;
    H.hold(0.3);
    H.move_to({o1.x, o1.z + 0.02}, 1.6);
    H.hold(0.3); H.grip(1); H.hold(0.3);
    H.move_to({o1.x, 0.5}, 0.8);
    Vec2 o0 = L.objs[0].p;
    H.move_to({o0.x, 0.5}, 1.6);
    H.move_to({o0.x, o0.z + L.objs[0].size / 2 + L.objs[1].size / 2 + 0.02}, 1.0);
    H.hold(0.3); H.release(); H.hold(0.3);
    H.move_to({0.0, 0.7}, 1.4);
    H.hold(0.3);
    T2 = teach_compile(R);
    assert(T2.compiled.ok);
    bool close_on_obj1 = false, carry_to_obj0 = false;
    for (const auto& S : T2.compiled.program.segs) {
      const Fact& f = T2.ledger.get(S.terminal_fact);
      if (S.grip == Grip::Close && f.frame == 3) close_on_obj1 = true;
      if (S.grip == Grip::Open && f.frame == 2) carry_to_obj0 = true;
    }
    std::printf("T2 compiled: %zu segs, close_on_obj1=%d carry_to_obj0=%d\n",
                T2.compiled.program.segs.size(), close_on_obj1, carry_to_obj0);
    assert(close_on_obj1 && carry_to_obj0);
  }
  {
    ArmLab L(88);
    calibrate(L);
    bool ok = run_program(L, T2, 60);
    const auto& a = L.objs[1], &b = L.objs[0];
    double err = std::hypot(a.p.x - b.p.x,
                            a.p.z - (b.p.z + b.size / 2 + a.size / 2));
    std::printf("T2 exec: done=%d halted=%d stack err %.3f m (obj0 at %.2f)\n",
                ok, int(L.halted), err, b.p.x);
    assert(ok);
    assert(err < 0.08);
  }

  // determinism: identical teach + identical execution seed => identical result
  {
    ArmLab La(77), Lb(77);
    calibrate(La); calibrate(Lb);
    run_program(La, T1, 60); run_program(Lb, T1, 60);
    assert(std::fabs(La.objs[0].p.x - Lb.objs[0].p.x) < 1e-12);
    assert(La.t == Lb.t);
  }

  std::puts("test_arm_teach: OK");
  return 0;
}
