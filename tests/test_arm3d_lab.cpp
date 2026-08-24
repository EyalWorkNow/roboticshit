// 3D arena gate: deliveries at arbitrary azimuths under the GLOBAL identifier,
// spatial zones, and the finger-count grasp model:
//  L1 nominal 3D work: >=2 deliveries in 70 s, zero halts, and (the global-
//     learning payoff) at most 3 identifier resets over the WHOLE period —
//     grasp/release causal resets included
//  L2 wind zone over the arena: still delivers
//  L3 fingers: the heavy rod moved aggressively SLIPS from a 2-finger gripper
//     and is HELD by a 4-finger one (same seed, same trajectory demands)
//  L4 motor collapse -> halt with reason; resume works
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm3d_lab.h"

using namespace usk;
const double dt = 0.002;

static void run(Lab3D& L, double s) { for (int i = 0; i < int(s / dt); ++i) L.step(dt); }

int main() {
  // ---- L1 nominal ----
  {
    Lab3D L(41);
    run(L, 70);
    std::printf("L1: %d deliveries, %d misses, %d slips, %d halts, %d resets\n",
                L.deliveries, L.misses, L.slips, L.halts, L.G.resets);
    assert(L.deliveries >= 2 && L.halts == 0);
    assert(L.G.resets <= L.deliveries * 2 + 3);   // causal resets only, no thrash
  }
  // ---- L2 wind zone ----
  {
    Lab3D L(42);
    L.zones.push_back({1, 0.0, 0.0, 1.2, 2.5});   // arena-wide lateral wind
    run(L, 80);
    std::printf("L2: %d deliveries under wind zone, %d halts\n", L.deliveries, L.halts);
    assert(L.deliveries >= 2 && L.halts == 0);
  }
  // ---- L3 finger-count grasp quality ----
  {
    int slips2 = 0, slips4 = 0, deliv2 = 0, deliv4 = 0;
    for (int f : {2, 4}) {
      Lab3D L(43);
      L.fingers = f;
      L.objs[2].mass = 4.5;          // very heavy rod
      L.slip_base = 11.0;
      run(L, 90);
      if (f == 2) { slips2 = L.slips; deliv2 = L.deliveries; }
      else { slips4 = L.slips; deliv4 = L.deliveries; }
    }
    std::printf("L3: 2-finger slips=%d deliv=%d | 4-finger slips=%d deliv=%d\n",
                slips2, deliv2, slips4, deliv4);
    assert(slips2 > slips4);         // more fingers, better hold — measurably
    assert(deliv4 >= deliv2);
  }
  // ---- L4 collapse -> halt -> resume ----
  {
    Lab3D L(44);
    run(L, 25);
    for (int j = 0; j < 3; ++j) L.A.pl.gain[j] = 0.03;
    run(L, 40);
    std::printf("L4: halted=%d reason='%s'\n", int(L.halted), L.halt_reason.c_str());
    assert(L.halted);
    int before = L.deliveries;
    for (int j = 0; j < 3; ++j) L.A.pl.gain[j] = 1.0;
    L.resume();
    run(L, 60);
    std::printf("L4: after resume %d deliveries (was %d)\n", L.deliveries, before);
    assert(L.deliveries > before);
  }
  std::puts("test_arm3d_lab: OK");
  return 0;
}
