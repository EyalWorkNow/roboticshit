// Gates for the skill algebra (MASTER_PLAN phase E):
//  A1 seq: two independently taught skills (deliver obj0 -> platform; stack
//     obj1 on obj0) composed and executed in a RELOCATED scene: obj0 ends on
//     the platform AND obj1 ends on obj0 — the frames make the composition
//     semantic (B's clauses resolve against the world A left behind).
//  A2 retarget: the deliver skill with its platform frame re-bound to obj2's
//     frame: obj0 is delivered ONTO obj2, wherever obj2 is. The ledger is
//     never edited (append-only): the substitution is execution-time.
//  A3 TRANSFER: the SAME 2-D-taught deliver skill executes on the 3-D torque
//     arm (yaw + identified dynamics) in a randomized 3-D scene — the
//     frame-relative clauses are the transferable substance; the body is a
//     detail. Envelope summaries propagate (min of parts).
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/skill_algebra.h"

using namespace usk;
const double dt = 0.002;

static void calibrate(ArmLab& L) { while (L.mode == ArmLab::CAL) L.step(dt); }

static TaughtTask teach_deliver(int seed) {
  ArmLab L(seed);
  TeachRecorder R;
  GhostHand H{{0.0, 0.7}, -1, &L, &R};
  Vec2 o0 = L.objs[0].p;
  H.hold(0.3);
  H.move_to({o0.x, o0.z + 0.02}, 1.6);
  H.hold(0.3); H.grip(0); H.hold(0.3);
  H.move_to({o0.x, 0.45}, 0.8);
  H.move_to({L.platform.x, 0.45}, 1.6);
  H.move_to({L.platform.x, L.platform.h + L.objs[0].size / 2 + 0.02}, 1.0);
  H.hold(0.3); H.release(); H.hold(0.3);
  H.move_to({0.0, 0.7}, 1.4);
  H.hold(0.3);
  return teach_compile(R);
}

static TaughtTask teach_stack(int seed) {
  ArmLab L(seed);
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
  return teach_compile(R);
}

int main() {
  TaughtTask DEL = teach_deliver(11);
  TaughtTask STK = teach_stack(22);
  assert(DEL.compiled.ok && STK.compiled.ok);
  SkillMeta mD = skill_meta("deliver", DEL), mS = skill_meta("stack", STK);
  double eps_seq = std::fmin(mD.eps_min, mS.eps_min);
  std::printf("skills: deliver eps_min %.3f, stack eps_min %.3f, "
              "seq envelope %.3f (weakest clause governs)\n",
              mD.eps_min, mS.eps_min, eps_seq);

  // ---------------- A1: seq in a relocated scene ----------------
  {
    ArmLab L(77);
    calibrate(L);
    bool ok = skill_seq_execute(L, DEL, STK, dt, 60);
    double e0 = std::hypot(L.objs[0].p.x - L.platform.x,
                           L.objs[0].p.z - (L.platform.h + L.objs[0].size / 2));
    double e1 = std::hypot(L.objs[1].p.x - L.objs[0].p.x,
                           L.objs[1].p.z - (L.objs[0].p.z + L.objs[0].size / 2 +
                                            L.objs[1].size / 2));
    std::printf("A1 seq: done=%d obj0->platform err %.3f, obj1->obj0 err %.3f\n",
                ok, e0, e1);
    assert(ok && e0 < 0.08 && e1 < 0.08);
  }

  // ---------------- A2: retarget platform -> obj2 ----------------
  {
    ArmLab L(88);
    calibrate(L);
    int fmap[16];
    for (int i = 0; i < 16; ++i) fmap[i] = i;
    fmap[6] = 4;                                   // platform frame -> obj2
    bool ok = skill_retarget_execute(L, DEL, fmap, dt, 60);
    double e = std::hypot(L.objs[0].p.x - L.objs[2].p.x,
                          L.objs[0].p.z - (L.objs[2].p.z + L.objs[2].size / 2 +
                                           L.objs[0].size / 2));
    std::printf("A2 retarget: done=%d obj0 stacked on obj2, err %.3f\n", ok, e);
    assert(ok && e < 0.12);
  }

  // ---------------- A3: 2-D skill on the 3-D torque arm ----------------
  {
    // identified 3-D arm (babble once)
    Arm3D A;
    GlobalDyn G;
    {
      const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
      double q0h[3] = {A.pl.q[0], A.pl.q[1], A.pl.q[2]};
      for (int i = 0; i < int(8 / dt); ++i) {
        double ts = i * dt, tau[3], qdb[3];
        for (int j = 0; j < 3; ++j) {
          double qref = q0h[j] + 0.55 * std::sin((1.1 + 0.4 * j) * ts + j);
          tau[j] = Kp[j] * (qref - A.pl.q[j]) - Kd[j] * A.pl.qd[j];
          qdb[j] = A.pl.qd[j];
        }
        A.step(0, tau, dt);
        double qdd[3];
        for (int j = 0; j < 3; ++j) qdd[j] = (A.pl.qd[j] - qdb[j]) / dt;
        G.observe(tau, A.pl.q, A.pl.qd, qdd, false, false, false);
      }
      G.lens[0] = A.pl.L[0]; G.lens[1] = A.pl.L[1]; G.lens[2] = A.pl.L[2];
    }
    // a randomized 3-D scene, nothing shared with the 2-D teaching layout
    World3 W;
    W.objs.push_back({{0.62, -0.31, 0.0275}, 1.5, 0.055});    // obj0
    W.objs.push_back({{0.31, 0.55, 0.025}, 0.8, 0.05});       // obj1
    W.platform = {-0.18, 0.62, 0.0};
    Transfer3D X(&W);
    bool ok = X.run(A, G, DEL, dt, 120);
    double e = std::hypot(W.objs[0].p.x - W.platform.x,
                          W.objs[0].p.y - W.platform.y);
    std::printf("A3 transfer 2D->3D: done=%d obj0 at (%.2f,%.2f,%.3f), "
                "platform (%.2f,%.2f), radial err %.3f, on top=%d\n",
                ok, W.objs[0].p.x, W.objs[0].p.y, W.objs[0].p.z,
                W.platform.x, W.platform.y, e,
                W.objs[0].p.z > W.plat_h * 0.9);
    assert(ok);
    assert(e < W.plat_r);
    assert(W.objs[0].p.z > W.plat_h * 0.9);
  }

  std::puts("test_skill_algebra: OK");
  return 0;
}
