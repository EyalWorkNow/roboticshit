// Walker gates — terrain-adaptive locomotion toward user-defined goals:
//  W1 flat ground: reaches a 3 m goal upright, no falls
//  W2 the user RAISES A HILL mid-path: still reaches the goal beyond it, and the
//     adaptation is observable (clearance/lean grow on the slope)
//  W3 the user ADDS WATER: crosses the pool; the drag coefficient is IDENTIFIED
//     (never read from truth) and the gait slows/steps higher in water
//  W4 an ice patch (mu 0.12): slip events teach mu_hat down, steps shorten,
//     and the goal is still reached
//  W5 an impossible cliff: honest halt naming the envelope, no thrashing
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/walker.h"

using namespace usk;
const double dt = 0.002;

static bool run_to_goal(Walker& W, double budget_s) {
  int n = static_cast<int>(budget_s / dt);
  for (int i = 0; i < n && !W.done() && !W.halted; ++i) W.step(dt);
  return W.done();
}

int main() {
  // ---- W1 flat ----
  {
    Terrain T;
    Walker W(&T);
    W.goals = {3.0};
    bool ok = run_to_goal(W, 40);
    std::printf("W1 flat: reached=%d t=%.1f falls=%d slips=%d\n", ok, W.t, W.falls, W.slips);
    assert(ok && W.falls == 0);
  }
  // ---- W2 hill raised by the user ----
  {
    Terrain T;
    Walker W(&T);
    W.goals = {5.0};
    // walk 1 m, then the user raises a hill across the path
    int n = static_cast<int>(60 / dt);
    bool raised = false;
    double max_clear = 0, max_lean = 0;
    for (int i = 0; i < n && !W.done() && !W.halted; ++i) {
      if (!raised && W.x > 1.0) { T.raise(3.0, 1.3, 0.55); raised = true; }
      W.step(dt);
      if (raised) { max_clear = std::fmax(max_clear, W.clearance); max_lean = std::fmax(max_lean, std::fabs(W.lean)); }
    }
    std::printf("W2 hill: reached=%d t=%.1f falls=%d max_clear=%.3f max_lean=%.2f slope_est=%.2f\n",
                W.done(), W.t, W.falls, max_clear, max_lean, W.slope_est);
    assert(W.done());
    assert(max_clear > 0.075);        // stepped higher on the hill
    assert(max_lean > 0.04);          // leaned into the slope
    assert(W.falls <= 2);
  }
  // ---- W3 water added by the user ----
  {
    Terrain T;
    T.raise(3.0, 1.6, -0.45);         // a basin
    Walker W(&T);
    W.goals = {5.5};
    int n = static_cast<int>(80 / dt);
    bool wet_ever = false;
    double cw_peak = 0, fmin = 2.0;
    for (int i = 0; i < n && !W.done() && !W.halted; ++i) {
      if (W.x > 1.0 && T.water < -1) T.water = -0.02;   // the user floods the basin
      W.step(dt);
      if (W.cw_true > 0) wet_ever = true;
      cw_peak = std::fmax(cw_peak, W.cw_hat);
      if (W.cw_hat > 2) fmin = std::fmin(fmin, W.freq);
    }
    std::printf("W3 water: reached=%d t=%.1f wet=%d cw_hat_peak=%.1f (true 14) freq_in_water=%.2f falls=%d\n",
                W.done(), W.t, wet_ever, cw_peak, fmin, W.falls);
    assert(W.done() && wet_ever);
    assert(cw_peak > 3.0);            // drag IDENTIFIED, not read
    assert(fmin < 1.3);               // gait slowed in water
  }
  // ---- W4 ICY HILL: physically unclimbable (tan(slope) > mu) — the walker
  //      must SLIP, LEARN the friction, and halt via the ADAPTIVE envelope ----
  {
    Terrain T;
    T.raise(3.0, 1.4, 0.55);          // slope tan ~ 0.4 on the flanks
    T.set_mu(3.0, 1.6, 0.12);         // ...coated with ice
    Walker W(&T);
    W.goals = {5.5};
    bool ok = run_to_goal(W, 90);
    std::printf("W4 icy hill: reached=%d slips=%d mu_hat=%.2f (true 0.12) halted=%d\n  reason='%s'\n",
                ok, W.slips, W.mu_hat, W.halted, W.reason.c_str());
    assert(!ok);
    assert(W.slips > 0);              // slip happened physically
    assert(W.mu_hat < 0.45);          // and was LEARNED
    assert(W.halted && W.reason.find("unclimbable") != std::string::npos);
  }
  // ---- W4b gentle icy slope: inside the friction envelope — crosses ----
  {
    Terrain T;
    T.raise(3.0, 2.6, 0.10);          // peak tan ~ 0.06 < mu 0.12
    T.set_mu(3.0, 2.4, 0.12);
    Walker W(&T);
    W.goals = {6.0};
    bool ok = run_to_goal(W, 120);
    std::printf("W4b gentle ice: reached=%d slips=%d mu_hat=%.2f falls=%d\n",
                ok, W.slips, W.mu_hat, W.falls);
    assert(ok);
  }
  // ---- W5 impossible cliff => honest halt ----
  {
    Terrain T;
    T.raise(3.0, 0.5, 1.6);           // near-vertical wall
    Walker W(&T);
    W.goals = {5.0};
    bool ok = run_to_goal(W, 60);
    std::printf("W5 cliff: reached=%d halted=%d reason='%s'\n", ok, W.halted, W.reason.c_str());
    assert(!ok && W.halted);
    assert(W.reason.find("envelope") != std::string::npos);
  }
  // ---- W6 TERRAIN MEMORY: stopping ON ice slips once and is REMEMBERED —
  //      the third pass brakes early (friction-limited taper) with no new slips ----
  {
    Terrain T;
    T.set_mu(3.0, 0.9, 0.12);
    Walker W(&T);
    W.goals = {3.0, 0.0, 3.0};       // the goal sits ON the ice, visited twice
    int n = static_cast<int>(240 / dt);
    int s1 = -1, s2 = -1;
    for (int i = 0; i < n && !W.done() && !W.halted; ++i) {
      W.step(dt);
      if (W.goals_reached == 1 && s1 < 0) s1 = W.slips;          // after pass 1
      if (W.goals_reached == 2 && s2 < 0) s2 = W.slips;          // after return
    }
    int s3 = W.slips - s2;
    double kmin = 2;
    for (int c = W.kidx(2.2); c <= W.kidx(3.8); ++c) kmin = std::fmin(kmin, W.known_mu[c]);
    std::printf("W6 memory: reached=%d slips pass1=%d pass3=%d known_mu@ice=%.2f falls=%d\n",
                W.done(), s1, s3, kmin, W.falls);
    assert(W.done() && W.falls == 0);
    assert(s1 >= 1);                         // the stop taught it the hard way once
    assert(kmin < 0.3);                      // the PLACE is remembered
    assert(s3 <= 1);                         // pre-adapted: braked early, no storm
  }
  // ---- W7 AUTONOMOUS EXPLORATION: no user goals at all — the walker sets its
  //      own, patrols the ground, and its map covers what it walked ----
  {
    Terrain T;
    T.set_mu(3.5, 0.8, 0.12);
    Walker W(&T);
    W.auto_explore = true;           // learn by yourself
    int n = static_cast<int>(150 / dt);
    for (int i = 0; i < n && !W.halted; ++i) W.step(dt);
    int visited = 0;
    for (int i = 0; i < Walker::KC; ++i) visited += W.visited[i];
    // now the USER plants a goal ON the far side of the patrolled ground
    W.auto_explore = false;
    W.goals.clear(); W.gi = 0; W.goals_reached = 0;
    W.goals = {5.5};
    bool ok = run_to_goal(W, 80);
    std::printf("W7 self-learn: self_goals=%d visited=%d/%d user_goal=%d falls=%d\n",
                W.self_goals, visited, Walker::KC, ok, W.falls);
    assert(W.self_goals >= 2 && visited > 15);   // it explored on its own
    assert(ok && W.falls == 0);                  // the user goal rides on known ground
  }
  // ---- W8 MIRRORED W4: the same icy hill approached from the EAST walking
  //      WEST — the halt must be direction-independent (regression gate for
  //      the travel-sign double-multiplication bug: 31k slips, no halt) ----
  {
    Terrain T;
    T.raise(3.0, 1.4, 0.55);
    T.set_mu(3.0, 1.6, 0.12);
    Walker W(&T);
    W.x = 6.5; W.z = T.height(6.5) + 0.5;
    W.goals = {0.5};
    bool ok = run_to_goal(W, 90);
    std::printf("W8 icy hill westward: reached=%d slips=%d halted=%d\n  reason='%s'\n",
                ok, W.slips, W.halted, W.reason.c_str());
    assert(!ok);
    assert(W.slips > 0 && W.slips < 5000);   // learned, not thrashing forever
    assert(W.halted && W.reason.find("unclimbable") != std::string::npos);
  }
  std::puts("test_walker: OK");
  return 0;
}
