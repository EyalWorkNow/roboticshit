// Articulated-arm gate ("train the model first"): before any task the arm learns
// its own body (link lengths from babbling — L1), then reaches task-space targets
// under exact coupled 3R dynamics while the physics changes: payload attach,
// gravity tilt+magnitude change, motor-gain drop. Ends with a gain collapse that
// must pin the adaptation and raise the halt flag. This validated law is what the
// live-lab JS port must match.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm.h"
#include "usk/philox.h"

using namespace usk;

int main() {
  PlanarArm arm;
  Rng rng(4242);
  const double dt = 0.002;  // 500 Hz — coupled dynamics want a finer step

  // ---------- phase 0: self-calibration + model pre-training (babbling) ----------
  // The SAME babbling episode feeds both identifiers: link lengths (kinematics)
  // AND the per-joint dynamic models — "train the model before the task".
  LengthCalib cal;
  cal.init();
  ArmAdaptive ja;
  double q0[3] = {arm.q[0], arm.q[1], arm.q[2]};
  for (int t = 0; t < 4000; ++t) {  // 8 s
    double ts = t * dt, tau[3], qref[3], qd_before[3], phi_ang[3], acc = 0;
    for (int j = 0; j < 3; ++j)
      qref[j] = q0[j] + 0.5 * std::sin((1.1 + 0.4 * j) * ts + j);
    // per-joint gains scaled to link inertia (uniform gains are discretely
    // unstable on the light distal joint: Kd*dt/M -> 2)
    const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
    for (int j = 0; j < 3; ++j) {
      tau[j] = Kp[j] * (qref[j] - arm.q[j]) - Kd[j] * arm.qd[j];
      qd_before[j] = arm.qd[j];
      acc += arm.q[j]; phi_ang[j] = acc;
    }
    arm.step(tau, dt);
    double qdd_m[3];
    for (int j = 0; j < 3; ++j) qdd_m[j] = (arm.qd[j] - qd_before[j]) / dt;
    ja.observe(qdd_m, tau, phi_ang, qd_before);
    Vec2 obs = arm.ee();
    obs.x += rng.uniform(-2e-3, 2e-3); obs.z += rng.uniform(-2e-3, 2e-3);  // vision noise
    if (t % 5 == 0) cal.observe(arm.q, obs, arm.base);
  }
  double lerr = 0;
  for (int j = 0; j < 3; ++j)
    lerr = std::fmax(lerr, std::fabs(cal.th[j] - arm.L[j]) / arm.L[j]);
  std::printf("calibration: l_hat = %.3f %.3f %.3f (true %.2f %.2f %.2f), worst err %.2f%%\n",
              cal.th[0], cal.th[1], cal.th[2], arm.L[0], arm.L[1], arm.L[2], lerr * 100);
  assert(lerr < 0.02);

  // ---------- adaptive task-space control ----------
  bool halted = false;

  auto run_to = [&](Vec2 tgt, int max_ticks) -> bool {
    double ix = 0, iz = 0;  // slow position integral (gravity-bias residual killer)
    double iw[3] = {0, 0, 0};                // joint-space torque integrals
    double qh[3] = {1.2, -0.9, -0.4};        // null-space posture target
    double best_dist = 1e9; int stall = 0;
    for (int t = 0; t < max_ticks; ++t) {
      Vec2 e = {tgt.x - arm.ee().x, tgt.z - arm.ee().z};
      ix = std::fmax(-0.15, std::fmin(0.15, ix + 1.5 * e.x * dt));
      iz = std::fmax(-0.15, std::fmin(0.15, iz + 1.5 * e.z * dt));
      double dist = std::hypot(e.x, e.z);
      double spd = std::hypot(arm.qd[0], arm.qd[1], arm.qd[2]);
      if (dist < 0.04 && spd < 0.3) return true;
      // task-space velocity ref -> damped-least-squares joint velocities (2x3 J)
      double J[6];
      PlanarArm::jacobian(cal.th, arm.q, J);
      // braking profile |v| = k*sqrt(dist): decelerates into the target instead
      // of orbiting through it (linear kp overshoots on a payload-slowed plant)
      double vmag = std::fmin(0.7, 1.1 * std::sqrt(std::fmax(dist, 1e-9)));
      double vx = vmag * e.x / std::fmax(dist, 1e-9) + ix;
      double vz = vmag * e.z / std::fmax(dist, 1e-9) + iz;
      // qd_des = J^T (J J^T + lam I)^-1 v
      double A = J[0]*J[0]+J[1]*J[1]+J[2]*J[2] + 0.01;
      double B = J[0]*J[3]+J[1]*J[4]+J[2]*J[5];
      double C = J[3]*J[3]+J[4]*J[4]+J[5]*J[5] + 0.01;
      double det = A * C - B * B;
      double wx = ( C * vx - B * vz) / det, wz = (-B * vx + A * vz) / det;
      double qd_des[3], phi_ang[3], acc = 0;
      for (int j = 0; j < 3; ++j) qd_des[j] = J[j] * wx + J[3 + j] * wz;
      // stall escape: a DLS + null-space equilibrium can lock just outside
      // tolerance at a singular posture — swap the null-space target to break it
      if (dist < best_dist - 0.005) { best_dist = dist; stall = 0; }
      else if (++stall > 1500) {
        qh[1] = -qh[1] * 0.5 - 0.9; qh[2] = -1.6 - qh[2];  // alternate elbow posture
        stall = 0; ix = iz = 0;
      }
      // null-space posture keeping: without it the redundant DOF slowly winds
      // toward singular postures on long holds (observed limit cycle)
      double pn[3];
      for (int j = 0; j < 3; ++j) pn[j] = 0.8 * (qh[j] - arm.q[j]);
      double pjx = 0, pjz = 0;  // J*pn
      for (int j = 0; j < 3; ++j) { pjx += J[j] * pn[j]; pjz += J[3 + j] * pn[j]; }
      double nx = (C * pjx - B * pjz) / det, nz = (-B * pjx + A * pjz) / det;
      for (int j = 0; j < 3; ++j) qd_des[j] += pn[j] - (J[j] * nx + J[3 + j] * nz);
      for (int j = 0; j < 3; ++j) { acc += arm.q[j]; phi_ang[j] = acc; }
      double ts = t * dt;
      // torque-level per-joint velocity PI (structure-stable within the declared
      // gain/inertia envelope; the integral absorbs gravity and gain changes).
      // The MIMO identifier runs as SUPERVISOR: model-consistency metric,
      // innovation resets, and out-of-envelope detection — not control inversion.
      static const double Kv[3] = {16, 7, 1.6}, KiJ[3] = {40, 18, 4};
      double tau[3], qd_before[3], tff[3];
      // supervisor-informed gravity feedforward: solve A tff = -bias. Feedforward
      // error cannot destabilize (the PI trims it); fades when model inconsistent.
      {
        double uz[3] = {0, 0, 0}, qz[3] = {0, 0, 0};
        ja.torque(uz, phi_ang, qz, tff);
      }
      double ffs = ja.resEma < 0.3 ? 1.0 : 0.3 / ja.resEma;
      double dith = 0.35 * std::fmin(1.0, ja.resEma / 0.15);
      for (int j = 0; j < 3; ++j) {
        double qde = qd_des[j] + dith * std::sin((3.1 + j) * ts + j) - arm.qd[j];
        iw[j] = std::fmax(-70.0, std::fmin(70.0, iw[j] + KiJ[j] * qde * dt));
        tau[j] = Kv[j] * qde + iw[j] + ffs * tff[j];
        qd_before[j] = arm.qd[j];
      }
      double mx = std::fmax(std::fabs(tau[0]), std::fmax(std::fabs(tau[1]), std::fabs(tau[2])));
      bool sat = mx > 80.0;
      if (sat) for (int j = 0; j < 3; ++j) tau[j] *= 80.0 / mx;
      arm.step(tau, dt);
      double qdd_m[3], u_mon[3];
      for (int j = 0; j < 3; ++j) { qdd_m[j] = (arm.qd[j] - qd_before[j]) / dt; u_mon[j] = 0; }
      (void)u_mon;
      ja.observe(qdd_m, tau, phi_ang, qd_before, sat);
      if (ja.pinned > 400) { halted = true; return false; }
    }
    return false;
  };

  // phase 1: nominal reaches. One retry per target mirrors L7's timeout->retry
  // (a fresh approach from the current posture with reset integrators).
  // targets inside the DECLARED dexterous workspace (<=72% reach with margin);
  // the workspace boundary is part of the envelope, not a stunt zone (spec §8)
  Vec2 targets[] = {{0.55, 0.45}, {0.3, 0.65}, {0.65, 0.2}, {0.35, 0.55}};
  auto reach = [&](Vec2 tgt, int ticks) { return run_to(tgt, ticks) || run_to(tgt, ticks); };
  int reached = 0;
  for (auto tgt : targets) reached += reach(tgt, 12000);
  std::printf("phase 1 (nominal): %d/4 targets\n", reached);
  assert(reached == 4);

  // phase 2: payload attach (a real physics change at the EE)
  arm.payload = 2.0;
  reached = 0;
  for (auto tgt : targets) reached += reach(tgt, 12000);
  std::printf("phase 2 (+2 kg payload): %d/4 targets\n", reached);
  assert(reached == 4);

  // phase 3: gravity tilt + magnitude (arena physics change)
  arm.field = [](Vec2){ return Vec2{4.9 * std::sin(0.35), -4.9 * std::cos(0.35)}; };
  reached = 0;
  for (auto tgt : targets) reached += reach(tgt, 12000);
  std::printf("phase 3 (half gravity, 20 deg tilt): %d/4 targets\n", reached);
  assert(reached == 4);

  // phase 4: motor gain drop to 70% — inside the DECLARED gain envelope
  // [0.65, 1.5] for the fixed-PI structure; outside it the system must HALT,
  // which phase 5 verifies. Robust means honest about the envelope (spec §8).
  arm.gain[0] = arm.gain[1] = arm.gain[2] = 0.7;
  reached = 0;
  for (auto tgt : targets) reached += reach(tgt, 15000);
  std::printf("phase 4 (gain 70%%, envelope floor 0.65): %d/4 targets\n", reached);
  assert(reached == 4);

  // audit: per-joint alpha estimate vs true effective value at final posture
  for (int j = 0; j < 3; ++j)
    std::printf("joint %d: A_hat diag %.3f vs alpha_true %.3f\n", j, ja.th[j][j],
                arm.alpha_true(j));

  // phase 5: joint-2 motor collapse -> adaptation pins -> halt flag
  arm.gain[1] = 0.002;
  bool ok = run_to({0.3, 0.65}, 12000);
  std::printf("phase 5 (motor collapse): reached=%d halted=%d\n", ok, halted);
  assert(!ok && halted);

  std::puts("test_arm_adaptive: OK");
  return 0;
}
