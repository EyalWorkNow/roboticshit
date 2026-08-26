#pragma once
// 3D arena world + executive over Arm3D with the GLOBAL identifier (arm3d.h).
// The browser 3D lab is a declared PORT of this file; test_arm3d_lab is the gate.
//
// Gripper model (declared grasp-QUALITY model, not per-finger contact): finger
// count sets the capture radius and the slip limit — the max load acceleration
// a held object can take before slipping out:
//   a_slip = slip_base * (fingers/2) / max(mass, 0.3)
// A heavy object moved aggressively SLIPS from a 2-finger gripper and is held
// by a 4-finger one — measurable, honest, and gated below.
#include <string>
#include <vector>

#include "usk/arm3d.h"

namespace usk {

struct Obj3 {
  int shape;                 // 0 cube, 1 ball, 2 rod, 3 ring
  double mass, size;
  Vec3d p{0, 0, 0}, v{0, 0, 0};
  enum State { Rest, Held, Free } state = Rest;
  bool delivered = false;
  double pending = 0;
};
struct Zone3 { int type; double x, y, r, s; };        // 0 well,1 wind(x),2 visc,3 slip
struct Obst3 { double x, y, w, d, h; };               // axis-aligned box on the floor

// Skill memory — the honest "grows with every action" mechanism: on each
// successful handling, the identified PAYLOAD-COLUMN parameters of that object
// are snapshotted (linearity makes them per-object composable: with two objects
// held, contributions ADD). On the next encounter the snapshot is injected
// straight into the model: no weigh pause, no reconvergence hole — cognitive
// retrieval of "how this object carries", measured and gated.
struct Skill {
  bool known = false;
  double mass_est = 0;
  double snap[3][3] = {};      // payload columns (9..11) per row
  int uses = 0;
};

class Lab3D {
 public:
  Arm3D A;
  GlobalDyn G;
  Skill skills[4];
  std::vector<Obj3> objs;
  std::vector<Zone3> zones;
  std::vector<Obst3> obstacles;
  struct { double x = 0.6, y = 0.4, r = 0.16, h = 0.16; } platform;
  int fingers = 2;
  double grip_force = 40.0;  // max grip force [N] at 2 fingers (80 N at 4)
  double noise = 0.004;

  int deliveries = 0, misses = 0, slips = 0, halts = 0;
  int weigh_skips = 0, trips = 0, multi_trips = 0;
  // SELF-LEARNING: when the model's own uncertainty (residual EMA) stays high
  // and the task motion is not rich enough to fix it, the arm schedules ITSELF
  // a short excitation episode — no operator involved.
  bool auto_learn = true;
  // tuning knobs, exposed for the self-curriculum (phase C): the machine may
  // amend these through gated experiments; 1.0 = the hand-tuned values
  double tune_vcap = 1.0;    // carry-speed scale
  double tune_care = 1.0;    // grip-load careful-carry strength
  double tune_weigh = 1.0;   // weigh-phase patience scale
  int self_practices = 0;
  double unc_t_ = 0;
  double t = 0;
  bool halted = false;
  std::string halt_reason;
  enum Mode { CAL, WORK } mode = CAL;
  enum Phase { REACH, WEIGH, CARRY, RETREAT } phase = REACH;

  explicit Lab3D(uint64_t seed = 99) : rng_(seed) {
    objs = {{0, 1.5, 0.055}, {1, 0.8, 0.05}, {2, 2.6, 0.10}, {3, 1.1, 0.055}};
    scatter();
    wire_field();
    for (int i = 0; i < 3; ++i) calq0_[i] = A.pl.q[i];
    cal_az_ = A.q0;
  }

  Vec3d world_field(Vec3d p) const {
    double gh = A.gmag * std::sin(A.tilt), gv = -A.gmag * std::cos(A.tilt);
    Vec3d f{gh * std::cos(A.tilt_az) + A.wind.x, gh * std::sin(A.tilt_az) + A.wind.y,
            gv + A.wind.z};
    for (const auto& z : zones) {
      if (std::hypot(p.x - z.x, p.y - z.y) > z.r) continue;
      if (z.type == 0) f.z -= z.s;
      else if (z.type == 1) f.x += z.s;
    }
    return f;
  }
  void wire_field() {
    // in-plane sampling converts through the current yaw to world coordinates
    A.pl.field = [this](Vec2 pp) {
      Vec3d w{pp.x * std::cos(A.q0), pp.x * std::sin(A.q0), pp.z};
      Vec3d f = world_field(w);
      return Vec2{f.x * std::cos(A.q0) + f.y * std::sin(A.q0), f.z};
    };
  }
  bool slip_at(double x, double y) const {
    for (const auto& z : zones)
      if (z.type == 3 && std::hypot(x - z.x, y - z.y) <= z.r) return true;
    return false;
  }
  double visc_mult(Vec3d p) const {
    double m = 1;
    for (const auto& z : zones)
      if (z.type == 2 && std::hypot(p.x - z.x, p.y - z.y) <= z.r) m += z.s;
    return m;
  }

  void scatter() {
    double az = rng_.uniform(0, 6.283);
    double pr = rng_.uniform(0.5, 0.8);
    platform.x = pr * std::cos(az); platform.y = pr * std::sin(az);
    for (auto& o : objs) {
      double a, r;
      bool clash;
      do {
        a = rng_.uniform(0, 6.283); r = rng_.uniform(0.35, 0.9);
        clash = std::hypot(r * std::cos(a) - platform.x, r * std::sin(a) - platform.y) < 0.3;
        for (const auto& q : objs)
          if (&q != &o && std::hypot(q.p.x - r * std::cos(a), q.p.y - r * std::sin(a)) < 0.18)
            clash = true;
      } while (clash);
      o.p = {r * std::cos(a), r * std::sin(a), o.size / 2};
      o.v = {0, 0, 0}; o.state = Obj3::Rest; o.delivered = false;
    }
  }

  double capture_radius() const { return fingers == 4 ? 0.14 : 0.10; }
  int capacity() const { return fingers == 4 ? 2 : 1; }
  double held_mass() const {
    double m = 0;
    for (int i = 0; i < n_held_; ++i) m += objs[held_[i]].mass;
    return m;
  }
  // FORCE-based grasp model: required force = m(|g|+|a_ee|) vs max grip force.
  // Static holds of ordinary objects are safe; heavy objects moved hard exceed
  // the 2-finger budget and slip; 4 fingers double it.
  double slip_limit(double mass) const {
    return grip_force * (fingers / 2.0) / std::fmax(mass, 0.05);
  }

  void resume() {
    halted = false;
    // an operator resume DECLARES the plant changed: the collapse-era parameters
    // are correct for the broken plant (theta absorbed 1/gain) and catastrophically
    // wrong for the repaired one — zero them and re-identify with a short babble
    for (int r = 0; r < 3; ++r)
      for (int i = 0; i < GlobalDyn::P; ++i) G.th[r][i] = 0;
    G.init(); G.resEma = 2.0; G.pinned = 0; 
    iw_[0] = iw_[1] = iw_[2] = 0; iw0_ = 0; seg_t_ = 0; retried_ = 0;
    grace_ = 500;
    mode = CAL; cal_t_ = 3.5;      // short re-identification episode (~4.5 s)
    for (int i = 0; i < 3; ++i) calq0_[i] = A.pl.q[i];
    cal_az_ = A.q0;
    have_cal0_ = false;            // repaired plant: re-baseline at this CAL
  }

  bool step(double dt) {
    t += dt;
    wire_field();
    for (auto& o : objs) obj_step(o, dt);
    housekeeping();
    if (halted) return false;

    Vec2 eep2 = A.pl.ee();
    Vec3d eew = A.ee_world();
    double phi[3]; Vec2 p4[4];
    A.pl.fk(A.pl.q, p4, phi);

    if (mode == CAL) {
      cal_t_ += dt;
      const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
      double tau[3], qdb[3];
      for (int j = 0; j < 3; ++j) {
        double qref = calq0_[j] + 0.5 * std::sin((1.1 + 0.4 * j) * cal_t_ + j)
                    + 0.22 * std::sin((2.7 + 0.5 * j) * cal_t_ + 2 * j);
        tau[j] = Kp[j] * (qref - A.pl.q[j]) - Kd[j] * (A.pl.qd[j] + noise * gauss());
        qdb[j] = A.pl.qd[j];
      }
      // yaw HELD STILL during calibration: yaw spin injects unmodeled
      // centrifugal torque that aliases the inertial columns (validity meter
      // caught this: consistent residuals, garbage global sweep)
      // hold yaw AT THE CURRENT azimuth: pulling toward zero from a work
      // azimuth spun the yaw to 16 rad/s and the unmodeled centrifugal
      // coupling poisoned the inertial columns (practice-burst probe)
      double tau0 = -8.0 * (A.q0 - cal_az_) - 4.0 * A.qd0;
      A.step(tau0, tau, dt);
      double qdd[3];
      for (int j = 0; j < 3; ++j) qdd[j] = (A.pl.qd[j] - qdb[j]) / dt;
      G.observe(tau, A.pl.q, A.pl.qd, qdd, false, std::fabs(A.qd0) > 1.0, false);
      if (cal_t_ > 8) { G.lens[0] = A.pl.L[0]; G.lens[1] = A.pl.L[1]; G.lens[2] = A.pl.L[2];
        // IDENTIFIED-ENVELOPE check: theta rows scale as 1/gain_j, so comparing
        // row norms against the FIRST calibration reads off the relative motor
        // gain. Self-practice can identify even a collapsed plant (theta absorbs
        // 1/gain) — the honest halt therefore moves from "innovation
        // unrecoverable" to a NAMED violation of the declared gain envelope.
        double worst = 1.0;
        for (int r = 0; r < 3; ++r) {
          double n0 = 0, n1 = 0;
          // inertial columns ONLY (0,3,6): gravity columns scale with g, not gain
          for (int i = 0; i < 9; i += 3) { n0 += th_cal0_[r][i] * th_cal0_[r][i]; n1 += G.th[r][i] * G.th[r][i]; }
          if (n0 == 0) continue;
          double g_rel = std::sqrt(n0 / std::fmax(n1, 1e-12));
          if (std::fabs(std::log(g_rel)) > std::fabs(std::log(worst))) worst = g_rel;
        }
        if (!have_cal0_) {
          for (int r = 0; r < 3; ++r)
            for (int i = 0; i < GlobalDyn::P; ++i) th_cal0_[r][i] = G.th[r][i];
          have_cal0_ = true;
        } else if (worst < 0.15 || worst > 1.8) {
          // threshold placement (multi-seed evidence, tools/paper_stats.cpp A3/A4):
          // true collapse measures 0.02-0.03x; short practice bursts on an
          // in-envelope plant measure down to 0.37x (short-episode excitation
          // bias) — 0.15 sits between the clusters with ~2.5x margin each way
          do_halt("identified motor gain ~" + std::to_string(worst).substr(0, 4) +
                  "x of calibration — outside the declared gain envelope");
          return false;
        }
        mode = WORK; next_object(); }
      return true;
    }

    if (pay_cool_ > 0) --pay_cool_;
    if (auto_learn && n_held_ == 0 && grace_ == 0 && pay_cool_ == 0) {
      // LIMP detection: residuals persistently above the healthy band mean the
      // task motion cannot excite what is wrong (soft resets reopen only the
      // gravity/payload channels — a gain change lives in the inertial columns)
      if (G.resEma > 0.55) unc_t_ += dt; else unc_t_ = std::fmax(0.0, unc_t_ - 2 * dt);
      if (unc_t_ > 2.5 && t - last_practice_ > 20.0) {
        ++self_practices;
        unc_t_ = 0; last_practice_ = t;
        G.reopen();                                 // excitation justifies reopening
        mode = CAL; cal_t_ = 3.5;                   // ~4.5 s self-scheduled burst
        for (int i = 0; i < 3; ++i) calq0_[i] = A.pl.q[i];
    cal_az_ = A.q0;
        return true;
      }
    }   // holding an object only PAUSES the accumulator (practice needs free hands)

    if (phase == WEIGH) {
      weigh_t_ += dt;
      // weigh ends when the identifier SETTLES, not on a fixed clock
      if (n_held_ == 0) {
        // the object was TORN out of the grip mid-weigh (weak squeeze):
        // abandon the weigh honestly (crashed on held_[-1] before this —
        // found by the self-curriculum's weak-grip episodes)
        phase = REACH; seg_t_ = 0; next_object();
        return true;
      }
      if ((weigh_t_ > 0.4 * tune_weigh && G.resEma < 0.45) ||
          weigh_t_ > 1.5 * tune_weigh) {
        int newest = held_[n_held_ - 1];
        Skill& sk = skills[newest];
        snapshot_delta(sk.snap);
        // the gravity-column parameter is m·|g|; divide by the CURRENT gravity
        sk.mass_est = std::hypot(sk.snap[0][1], sk.snap[0][2]) / std::fmax(A.gmag, 0.5);
        sk.known = true;
        post_pick();
      }
    }

    Vec3d tgt = target();
    // decompose: yaw to target azimuth; in-plane (r,z) toward (r_t, z_t)
    double az_t = std::atan2(tgt.y, tgt.x);
    double r_t = std::hypot(tgt.x, tgt.y), z_t = tgt.z;
    double az_err = std::atan2(std::sin(az_t - A.q0), std::cos(az_t - A.q0));
    double er = r_t - eep2.x, ez = z_t - eep2.z;
    double dist3 = std::hypot(eew.x - tgt.x, eew.y - tgt.y, eew.z - tgt.z);
    double spd = std::hypot(A.pl.qd[0], A.pl.qd[1], A.pl.qd[2]) + std::fabs(A.qd0);
    seg_t_ += dt;

    if (phase != WEIGH && dist3 < 0.05 && spd < 0.4) { on_terminal(eew, phi); return true; }
    if (seg_t_ > 16) {
      if (retried_ < 1) { ++retried_; seg_t_ = 0; G.init(); }
      else { do_halt("target unreachable twice under current physics"); return false; }
    }

    // yaw: PI on azimuth — the INTEGRAL is load-bearing: tilt/wind put a
    // CONSTANT gravity torque on the yaw axis, and P-only control leaves a
    // standing azimuth sag (r·Δaz ~ 0.2 m) that blocks the terminal forever
    // anti-windup: integrate only near the target azimuth (hold, not swing)
    if (std::fabs(az_err) < 0.5) iw0_ = std::fmax(-22.0, std::fmin(22.0, iw0_ + 9.0 * az_err * dt));
    else iw0_ *= 0.995;
    double tau0 = 26.0 * az_err + iw0_ - 14.0 * A.qd0;
    tau0 = std::fmax(-40.0, std::fmin(40.0, tau0));

    // in-plane: braking profile + GLOBAL inverse-dynamics feedforward + PI trim
    double dp = std::hypot(er, ez);
    double conf = 1.0 / (1.0 + G.resEma);          // model confidence in [0,1]
    double vcap = (0.55 + 0.6 * conf) * tune_vcap; // aggressive only when sure
    if (n_held_ > 0) {                              // careful when the grip strains
      double head = 1.6 - 1.5 * grip_load_ * tune_care;
      vcap *= std::fmax(0.22, std::fmin(1.0, head));
    } else grip_load_ *= 0.995;
    double vmag = std::fmin(vcap, (1.0 + 0.6 * conf) * std::sqrt(std::fmax(dp, 1e-9)));
    double vr = vmag * er / std::fmax(dp, 1e-9), vz = vmag * ez / std::fmax(dp, 1e-9);
    double J[6];
    PlanarArm::jacobian(G.lens, A.pl.q, J);
    double Aq = J[0]*J[0]+J[1]*J[1]+J[2]*J[2] + 0.01, B = J[0]*J[3]+J[1]*J[4]+J[2]*J[5],
           C = J[3]*J[3]+J[4]*J[4]+J[5]*J[5] + 0.01, det = Aq * C - B * B;
    double wx = (C * vr - B * vz) / det, wz2 = (-B * vr + Aq * vz) / det;
    double qd_des[3], noisy[3];
    for (int j = 0; j < 3; ++j) {
      qd_des[j] = J[j] * wx + J[3 + j] * wz2;
      noisy[j] = A.pl.qd[j] + noise * gauss();
    }
    double qdd_des[3], tau[3], qdb[3];
    for (int j = 0; j < 3; ++j) qdd_des[j] = 9.0 * (qd_des[j] - noisy[j]);
    G.feedforward(A.pl.q, A.pl.qd, qdd_des, tau);
    for (int j = 0; j < 3; ++j) tau[j] = std::fmax(-60.0, std::fmin(60.0, tau[j]));
    for (int j = 0; j < 3; ++j) {
      iw_[j] = std::fmax(-30.0, std::fmin(30.0, iw_[j] + 10.0 * (qd_des[j] - noisy[j]) * dt));
      tau[j] += 2.5 * (qd_des[j] - noisy[j]) + iw_[j];
      qdb[j] = A.pl.qd[j];
    }
    double mx = std::fmax(std::fabs(tau[0]), std::fmax(std::fabs(tau[1]), std::fabs(tau[2])));
    bool sat = mx > 80;
    if (sat) for (int j = 0; j < 3; ++j) tau[j] *= 80 / mx;
    double visc = visc_mult(eew);
    A.pl.drag_mult = visc;
    // the floor is solid for the EE (in-plane vertical penalty through J^T)
    if (eep2.z < 0.03) {
      double Fz = 600 * (0.03 - eep2.z);
      for (int j = 0; j < 3; ++j)
        tau[j] += J[3 + j] * Fz / std::fmax(A.pl.gain[j], 1e-6);
      floor_cool_ = 200;
    }
    A.step(tau0, tau, dt);
    // held objects follow; SLIP: SHARED force budget across everything held —
    // required = (sum of masses)·(|g|+|a_ee|) vs grip_force·(fingers/2); when it
    // exceeds, the LAST-attached object is dropped first
    if (n_held_ > 0) {
      Vec3d e2 = A.ee_world();
      Vec3d g = world_field(e2);
      double a_load = std::hypot(g.x, g.y, g.z);
      double qdd_m[3];
      for (int j = 0; j < 3; ++j) qdd_m[j] = (A.pl.qd[j] - qdb[j]) / dt;
      double ar = J[0]*qdd_m[0]+J[1]*qdd_m[1]+J[2]*qdd_m[2];
      double az2 = J[3]*qdd_m[0]+J[4]*qdd_m[1]+J[5]*qdd_m[2];
      a_load += std::hypot(ar, az2);
      a_ema_ = 0.98 * a_ema_ + 0.02 * a_load;
      // PHYSICAL GRASP: a held object is NOT glued to the EE — it is a free
      // mass coupled through a finger spring-damper whose force is CLAMPED to
      // the shared finger budget. Slip = the object really sliding in the
      // grip; a drop = the coupling really torn (error beyond finger span).
      Vec3d vee{0, 0, 0};
      if (ee_prev_ok_) vee = {(e2.x - ee_prev_.x) / dt, (e2.y - ee_prev_.y) / dt,
                              (e2.z - ee_prev_.z) / dt};
      ee_prev_ = e2; ee_prev_ok_ = true;
      const double kg_ = 900.0;                          // grip stiffness [N/m]
      double Fmax = grip_force * (fingers / 2.0) / std::fmax(1, n_held_);
      if (slip_cool2_ > 0) --slip_cool2_;
      for (int i = 0; i < n_held_; ++i) {
        auto& o = objs[held_[i]];
        Vec3d anc{e2.x + 0.045 * i, e2.y, e2.z - 0.02};
        Vec3d err{anc.x - o.p.x, anc.y - o.p.y, anc.z - o.p.z};
        double cg = 2.0 * std::sqrt(kg_ * o.mass);       // ~critical damping
        Vec3d F{kg_ * err.x + cg * (vee.x - o.v.x),
                kg_ * err.y + cg * (vee.y - o.v.y),
                kg_ * err.z + cg * (vee.z - o.v.z)};
        double Fm = std::hypot(F.x, F.y, F.z);
        grip_load_ = 0.97 * grip_load_ + 0.03 * (Fm / std::fmax(Fmax, 1e-6));
        if (Fm > Fmax) {                                 // fingers at their limit
          double sc = Fmax / Fm;
          F.x *= sc; F.y *= sc; F.z *= sc;
          if (slip_cool2_ == 0) { ++slips; slip_cool2_ = 40; }
        }
        Vec3d g = world_field(o.p);
        o.v.x += (F.x / o.mass + g.x) * dt;
        o.v.y += (F.y / o.mass + g.y) * dt;
        o.v.z += (F.z / o.mass + g.z) * dt;
        o.p.x += o.v.x * dt; o.p.y += o.v.y * dt; o.p.z += o.v.z * dt;
        if (std::hypot(err.x, err.y, err.z) > 0.11) {    // torn out of the grip
          o.state = Obj3::Free;
          for (int k = i; k < n_held_ - 1; ++k) held_[k] = held_[k + 1];
          --n_held_; --i;
          A.pl.payload = held_mass(); ++slips;
          G.payload_reset(); G.resEma = std::fmax(G.resEma, 2.0); pay_cool_ = 400;
          for (int r = 0; r < 3; ++r)   // keep the still-held objects' contribution
            for (int k = 0; k < 3; ++k) G.th[r][9 + k] = 0;
          if (n_held_ == 0 && phase == CARRY) { phase = REACH; seg_t_ = 0; }
        }
      }
    }
    double qdd_m[3];
    for (int j = 0; j < 3; ++j) qdd_m[j] = (A.pl.qd[j] - qdb[j]) / dt;
    if (grace_ > 0) --grace_;
    if (floor_cool_ > 0) --floor_cool_;
    bool exo = std::fabs(A.qd0) > 1.0 || visc > 1.05 || grace_ > 0 || floor_cool_ > 0;
    G.observe(tau, A.pl.q, A.pl.qd, qdd_m, sat, exo, n_held_ > 0);
    if (G.pinned > 400) { do_halt("innovation unrecoverable — outside declared envelope"); return false; }
    return true;
  }

  int grasped() const { return n_held_ > 0 ? held_[0] : -1; }
  int n_held() const { return n_held_; }
  int cur() const { return cur_; }
  Phase ph() const { return phase; }

 private:
  Rng rng_;
  double cal_t_ = 0, calq0_[3];
  double iw_[3] = {0, 0, 0}, iw0_ = 0, best_ = 1e9, seg_t_ = 0, weigh_t_ = 0;
  int retried_ = 0, cur_ = 0, grace_ = 0, floor_cool_ = 0, pay_cool_ = 400;
  int held_[2] = {-1, -1}, n_held_ = 0;
  double th_cal0_[3][GlobalDyn::P] = {};
  double last_practice_ = -100, cal_az_ = 0;
  bool have_cal0_ = false;
  double a_ema_ = 0, th_at_attach_[3][3] = {};
  Vec3d ee_prev_{};
  bool ee_prev_ok_ = false;
  int slip_cool2_ = 0;
  double grip_load_ = 0;

  double gauss() {
    double u1 = rng_.u01(), u2 = rng_.u01();
    return std::sqrt(-2.0 * std::log(std::fmax(u1, 1e-12))) * std::cos(6.283185307 * u2);
  }
  Vec3d target() const {
    if (phase == REACH) { const auto& o = objs[cur_]; return {o.p.x, o.p.y, o.p.z + 0.02}; }
    if (phase == CARRY) return {platform.x, platform.y, platform.h + objs[cur_].size + 0.06};
    return {-0.45 * platform.x / std::fmax(std::hypot(platform.x, platform.y), 0.1),
            -0.45 * platform.y / std::fmax(std::hypot(platform.x, platform.y), 0.1), 0.75};
  }
  void snapshot_delta(double out[3][3]) const {  // current payload block - attach-time
    for (int r = 0; r < 3; ++r)
      for (int k = 0; k < 3; ++k) out[r][k] = G.th[r][9 + k] - th_at_attach_[r][k];
  }
  void on_terminal(Vec3d eew, const double phi[3]) {
    (void)phi;
    if (phase == REACH) {
      auto& o = objs[cur_];
      if (std::hypot(eew.x - o.p.x, eew.y - o.p.y, eew.z - o.p.z) < capture_radius()) {
        if (n_held_ == 1) {   // first object's params are mature at second attach
          Skill& s0 = skills[held_[0]];
          for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) s0.snap[r][k] = G.th[r][9 + k];
          s0.mass_est = std::hypot(s0.snap[0][1], s0.snap[0][2]) / std::fmax(A.gmag, 0.5);
          s0.known = true;
        }
        held_[n_held_++] = cur_; o.state = Obj3::Held; A.pl.payload = held_mass();
        for (int r = 0; r < 3; ++r)
          for (int k = 0; k < 3; ++k) th_at_attach_[r][k] = G.th[r][9 + k];
        Skill& sk = skills[cur_];
        if (sk.known && std::fabs(sk.mass_est - o.mass) < 0.35 * std::fmax(o.mass, 0.4)) {
          // COGNITIVE RETRIEVAL: inject the remembered payload parameters —
          // no weigh pause, no reconvergence hole (composes additively)
          for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k) G.th[r][9 + k] += sk.snap[r][k];
          ++sk.uses; ++weigh_skips; a_ema_ = A.gmag;
          post_pick();
        } else {
          G.payload_reset();
          for (int r = 0; r < 3; ++r)                       // keep prior objects' part
            for (int k = 0; k < 3; ++k) G.th[r][9 + k] = th_at_attach_[r][k];
          G.resEma = std::fmax(G.resEma, 2.0); pay_cool_ = 400;
          weigh_t_ = 0; a_ema_ = A.gmag;
          phase = WEIGH;
        }
      }
    } else if (phase == CARRY) {
      // release ALL held objects side by side on the platform; store skills
      for (int i = 0; i < n_held_; ++i) {
        auto& o = objs[held_[i]];
        o.state = Obj3::Free;
        o.p = {eew.x + 0.05 * i, eew.y + 0.04 * i, eew.z - 0.02 - 0.001 * i};
        o.v = {0, 0, 0};
        o.delivered = true; o.pending = t + 1.2;
      }
      // refresh skills with MATURE parameters at release: a single object gets
      // the whole payload block; with two held, LINEARITY splits them — the
      // second object's contribution = total − first's (mature) snapshot
      if (n_held_ == 1) {
        Skill& sk = skills[held_[0]];
        for (int r = 0; r < 3; ++r)
          for (int k = 0; k < 3; ++k) sk.snap[r][k] = G.th[r][9 + k];
        sk.mass_est = std::hypot(sk.snap[0][1], sk.snap[0][2]) / std::fmax(A.gmag, 0.5);
        sk.known = true;
      } else if (n_held_ == 2) {
        Skill& s1 = skills[held_[0]];
        Skill& s2 = skills[held_[1]];
        for (int r = 0; r < 3; ++r)
          for (int k = 0; k < 3; ++k) s2.snap[r][k] = G.th[r][9 + k] - s1.snap[r][k];
        s2.mass_est = std::hypot(s2.snap[0][1], s2.snap[0][2]) / std::fmax(A.gmag, 0.5);
        s2.known = true;
      }
      if (n_held_ >= 2) ++multi_trips;
      ++trips;
      n_held_ = 0; A.pl.payload = 0;
      G.payload_reset(); G.resEma = std::fmax(G.resEma, 2.0); pay_cool_ = 400;
      phase = RETREAT;
    } else { next_object(); return; }
    seg_t_ = 0; retried_ = 0; best_ = 1e9;
  }
  // after a pick (weighed or primed): pick another if capacity allows, else carry
  void post_pick() {
    int next = -1;
    for (int i = 0; i < 4; ++i) {
      bool is_held = false;
      for (int h = 0; h < n_held_; ++h) is_held |= held_[h] == i;
      if (!objs[i].delivered && !is_held) { next = i; break; }
    }
    if (n_held_ < capacity() && next >= 0) { cur_ = next; phase = REACH; }
    else phase = CARRY;
    seg_t_ = 0; retried_ = 0; best_ = 1e9;
  }
  void next_object() {
    bool all = true;
    for (const auto& o : objs) all = all && o.delivered;
    if (all) scatter();
    for (int i = 0; i < 4; ++i)
      if (!objs[i].delivered) { cur_ = i; break; }
    phase = REACH; seg_t_ = 0; retried_ = 0; best_ = 1e9;
  }
  void housekeeping() {
    for (auto& o : objs) {
      if (o.state == Obj3::Rest && std::hypot(o.p.x, o.p.y) > 1.0) {
        double a = rng_.uniform(0, 6.283), r = rng_.uniform(0.35, 0.9);
        o.p = {r * std::cos(a), r * std::sin(a), o.size / 2};
        o.delivered = false;
      }
      if (o.pending > 0 && t > o.pending && o.state == Obj3::Rest) {
        o.pending = 0;
        bool on = std::hypot(o.p.x - platform.x, o.p.y - platform.y) < platform.r + 0.03 &&
                  o.p.z > platform.h - 0.03;
        if (on) ++deliveries;
        else { o.delivered = false; ++misses; }
      }
    }
  }
  void obj_step(Obj3& o, double dt) {
    if (o.state != Obj3::Free) return;
    bool on_plat = std::hypot(o.p.x - platform.x, o.p.y - platform.y) < platform.r;
    double floor_z = (on_plat ? platform.h : 0) + o.size / 2;
    for (const auto& ob : obstacles)
      if (o.p.x > ob.x && o.p.x < ob.x + ob.w && o.p.y > ob.y && o.p.y < ob.y + ob.d &&
          o.p.z >= ob.h * 0.6)
        floor_z = std::fmax(floor_z, ob.h + o.size / 2);
    Vec3d g = world_field(o.p);
    o.v.x += g.x * dt; o.v.y += g.y * dt; o.v.z += g.z * dt;
    o.p.x += o.v.x * dt; o.p.y += o.v.y * dt; o.p.z += o.v.z * dt;
    if (o.p.z <= floor_z) {
      o.p.z = floor_z; o.v.z = 0;
      bool slip = slip_at(o.p.x, o.p.y);
      double mu = slip ? (o.shape == 1 ? 0.02 : 0.08) : (o.shape == 1 ? 0.55 : 3.0);
      double dec = mu * std::fabs(g.z) * dt;
      double vh = std::hypot(o.v.x, o.v.y);
      if (vh <= dec) { o.v.x = o.v.y = 0; o.state = Obj3::Rest; }
      else { o.v.x -= o.v.x / vh * dec; o.v.y -= o.v.y / vh * dec; }
    }
  }
  void do_halt(const std::string& r) { halted = true; halt_reason = r; ++halts; }
};

}  // namespace usk
