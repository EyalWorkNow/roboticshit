// CI gate for the lab world+executive (the browser demo is a PORT of arm_lab.h).
// Deterministic, seeded scenarios:
//   G1 nominal: calibration then >=2 deliveries in 60 sim-s, zero halts
//   G2 obstacle: a barrier in the arena, deliveries still happen (avoidance+contact)
//   G3 slippery platform: delivery MISSES are detected (honest), and after the
//      zone is removed the object is re-picked and delivered
//   G4 chaos: seeded random physics events every ~3 s for 150 sim-s inside the
//      envelope -> >=5 deliveries, zero halts, weigh estimates sane
//   G5 collapse: motor gain outside the envelope -> halt with reason; resume
//      after restoring gain -> work continues
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm_lab.h"

using namespace usk;
const double dt = 0.002;

static void run(ArmLab& L, double seconds) {
  int n = static_cast<int>(seconds / dt);
  for (int i = 0; i < n; ++i) L.step(dt);
}

int main() {
  // ---- G1: nominal ----
  {
    ArmLab L(101);
    run(L, 60);
    std::printf("G1 nominal: %d deliveries, %d misses, %d halts (cal l_hat %.3f %.3f %.3f)\n",
                L.deliveries, L.misses, L.halts, L.cal.th[0], L.cal.th[1], L.cal.th[2]);
    assert(L.deliveries >= 2);
    assert(L.halts == 0);
    for (int j = 0; j < 3; ++j)
      assert(std::fabs(L.cal.th[j] - L.arm.L[j]) / L.arm.L[j] < 0.02);
  }

  // ---- G2: obstacle in the arena ----
  {
    ArmLab L(202);
    L.obstacles.push_back({0.26, 0.0, 0.15, 0.42});  // mid-arena wall
    run(L, 90);
    std::printf("G2 obstacle: %d deliveries, %d halts\n", L.deliveries, L.halts);
    assert(L.deliveries >= 2);
    assert(L.halts == 0);
  }

  // ---- G3: slippery platform -> honest miss -> recovery after zone removed ----
  {
    ArmLab L(303);
    run(L, 7);  // finish calibration first
    L.zones.push_back({LabZone::Slip, L.platform.x, 0.5, 1});
    L.gtilt = 0.15;  // tilt so released objects actually slide off
    run(L, 60);
    std::printf("G3 slip phase: %d deliveries, %d misses\n", L.deliveries, L.misses);
    assert(L.misses >= 1);          // the failure is DETECTED, not silently absorbed
    L.zones.clear();
    L.gtilt = 0;
    int before = L.deliveries;
    run(L, 60);
    std::printf("G3 after removal: %d deliveries (was %d)\n", L.deliveries, before);
    assert(L.deliveries > before);  // re-pick succeeded
  }

  // ---- G4: seeded chaos inside the envelope ----
  {
    ArmLab L(404);
    Rng crng(4040);
    double next_ev = 8;
    int applied = 0;
    int n = static_cast<int>(150 / dt);
    for (int i = 0; i < n; ++i) {
      if (L.t > next_ev && !L.halted) {
        next_ev = L.t + 2.5 + 2.0 * crng.u01();
        int pick = static_cast<int>(crng.uniform(0, 5));
        if (pick == 0) L.gtilt = crng.uniform(-0.35, 0.35);
        else if (pick == 1) L.gmag = crng.uniform(5, 13);
        else if (pick == 2) { double g = crng.uniform(0.7, 1.4); for (int j = 0; j < 3; ++j) L.arm.gain[j] = g; }
        else if (pick == 3) L.arm.fric = crng.uniform(0.2, 2.2);
        else {
          auto& o = L.objs[static_cast<int>(crng.uniform(0, 4))];
          o.mass = crng.uniform(0.4, 3.5);
          if (L.grasped() == static_cast<int>(&o - &L.objs[0])) L.arm.payload = o.mass;
        }
        ++applied; ++L.events;
      }
      L.step(dt);
    }
    std::printf("G4 chaos: %d events applied, %d deliveries, %d misses, %d halts, last weigh %.2f\n",
                applied, L.deliveries, L.misses, L.halts, L.last_weigh_est);
    assert(applied >= 30);
    assert(L.deliveries >= 5);
    assert(L.halts == 0);
    assert(L.last_weigh_est > 0.05 && L.last_weigh_est < 12.0);  // sane, order-of-magnitude
  }

  // ---- G5: envelope collapse -> halt -> operator resume ----
  {
    ArmLab L(505);
    run(L, 20);
    int before = L.deliveries;
    for (int j = 0; j < 3; ++j) L.arm.gain[j] = 0.05;
    run(L, 40);
    std::printf("G5 collapse: halted=%d reason='%s'\n", int(L.halted), L.halt_reason.c_str());
    assert(L.halted && L.halts == 1);
    assert(L.halt_reason.find("envelope") != std::string::npos ||
           L.halt_reason.find("unreachable") != std::string::npos);
    for (int j = 0; j < 3; ++j) L.arm.gain[j] = 1.0;   // operator restores the plant
    L.resume();
    run(L, 60);
    std::printf("G5 after resume: %d deliveries (was %d), halts=%d\n",
                L.deliveries, before, L.halts);
    assert(L.deliveries > before);
    assert(L.halts == 1);
  }

  // ---- G6: 20-seed sweep with random operator obstacles ----
  // an obstacle CAN legitimately block the task (e.g. dropped onto the platform)
  // -> honest 'unreachable' escalation is allowed; what must NEVER happen is an
  // innovation-halt from explained contact (the class of bug fixed here).
  {
    int unreachable = 0, innovation = 0, delivered_runs = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
      ArmLab L(seed);
      Rng r(seed * 7 + 1);
      double side = r.u01() < 0.5 ? -1 : 1;
      double ox = side > 0 ? r.uniform(0.25, 0.7) : r.uniform(-0.75, -0.4);
      double oh = r.uniform(0.3, 0.55);
      bool placed = false;
      int n = static_cast<int>(75 / dt);
      for (int i = 0; i < n; ++i) {
        if (!placed && L.t > 8) { L.obstacles.push_back({ox, 0, 0.16, oh}); placed = true; }
        L.step(dt);
        if (L.halted) break;
      }
      if (L.halted) {
        if (L.halt_reason.find("unreachable") != std::string::npos) ++unreachable;
        else ++innovation;
      }
      if (L.deliveries >= 2) ++delivered_runs;
    }
    std::printf("G6 sweep: %d/20 runs with >=2 deliveries, %d honest unreachable halts, %d innovation halts\n",
                delivered_runs, unreachable, innovation);
    assert(innovation == 0);        // explained contact must never read as anomaly
    assert(delivered_runs >= 10);   // majority of random layouts remain workable
  }

  std::puts("test_arm_lab: OK");
  return 0;
}
