#pragma once
// Arm-lab world + executive, host reference (the CI-GATED core of the live demo).
// Everything the browser lab does lives HERE first: objects (mass/shape/size),
// operator zones (gravity well / wind / viscous / slippery), solid obstacles
// (potential-field avoidance + real contact force through J^T), the
// REACH -> GRASP(+causal reset) -> WEIGH -> CARRY -> RELEASE -> RETREAT cycle,
// scripted deterministic chaos, and the halt/resume envelope flow.
// usk_physics_gauntlet.html is a PORT of this file; test_arm_lab.cpp is the gate.
#include <string>
#include <vector>

#include "usk/arm.h"
#include "usk/l5_ledger.h"
#include "usk/l6_compiler.h"
#include "usk/philox.h"

namespace usk {

struct LabObject {
  enum Shape { Cube, Ball, Rod, Ring } shape;
  double mass, size;
  Vec2 p{0, 0}, v{0, 0};
  enum State { Rest, Held, Free } state = Rest;
  bool delivered = false;
  double pending_check = 0;
};

struct LabZone {
  enum Type { Well, Wind, Visc, Slip } type;
  double x, w, s;
};

struct LabObstacle { double x, z, w, h; };

class ArmLab {
 public:
  PlanarArm arm;
  ArmAdaptive ja;
  LengthCalib cal;
  std::vector<LabObject> objs;
  std::vector<LabZone> zones;
  std::vector<LabObstacle> obstacles;
  struct { double x = 0.72, w = 0.24, h = 0.16; } platform;
  double gmag = 9.81, gtilt = 0, noise = 0.004;

  // metrics / status
  int deliveries = 0, misses = 0, events = 0, halts = 0;
  double t = 0;
  bool halted = false;
  std::string halt_reason;
  enum Mode { CAL, WORK } mode = CAL;
  enum Phase { REACH, WEIGH, CARRY, RETREAT } phase = REACH;

  explicit ArmLab(uint64_t seed = 777) : rng_(seed) {
    arm.q[0] = 1.9; arm.q[1] = -1.2; arm.q[2] = -0.5;
    arm.base = {0, 0.14};
    objs = {{LabObject::Cube, 1.5, 0.055}, {LabObject::Ball, 0.8, 0.05},
            {LabObject::Rod, 2.2, 0.10},  {LabObject::Ring, 1.1, 0.055}};
    arm.field = [this](Vec2 p) { return field(p); };
    scatter();
    cal.init();
    ja.init();
    cal_q0_[0] = arm.q[0]; cal_q0_[1] = arm.q[1]; cal_q0_[2] = arm.q[2];
  }

  Vec2 field(Vec2 p) const {
    double gx = gmag * std::sin(gtilt), gz = -gmag * std::cos(gtilt);
    for (const auto& z : zones) {
      if (p.x < z.x - z.w / 2 || p.x > z.x + z.w / 2) continue;
      if (z.type == LabZone::Well) gz -= z.s;
      else if (z.type == LabZone::Wind) gx += z.s;
    }
    return {gx, gz};
  }
  bool slip_at(double x) const {
    for (const auto& z : zones)
      if (z.type == LabZone::Slip && x >= z.x - z.w / 2 && x <= z.x + z.w / 2) return true;
    return false;
  }
  Vec2 ee() const { return arm.ee(); }

  void scatter() {
    platform.x = rng_.uniform(0.45, 0.85) * (rng_.u01() < 0.5 ? -1 : 1);
    for (auto& o : objs) {
      double x;
      bool clash;
      do {
        x = rng_.uniform(0.3, 0.92) * (rng_.u01() < 0.5 ? -1 : 1);
        clash = std::fabs(x - platform.x) < 0.28;
        for (const auto& q : objs)
          if (&q != &o && std::fabs(q.p.x - x) < 0.16) clash = true;
      } while (clash);
      o.p = {x, o.size / 2}; o.v = {0, 0}; o.state = LabObject::Rest; o.delivered = false;
    }
  }

  void resume() {  // operator acknowledge (gated by the caller on the envelope)
    halted = false;
    ja.init(); ja.resEma = 0.5; ja.pinned = 0;
    iw_[0] = iw_[1] = iw_[2] = 0; ix_ = iz_ = 0; seg_t_ = 0; retried_ = 0;
  }

  // one 500 Hz tick; returns false while halted
  bool step(double dt) {
    t += dt;
    for (auto& o : objs) obj_step(o, dt);
    check_deliveries();
    if (halted) return false;

    double noisy_qd[3];
    for (int j = 0; j < 3; ++j) noisy_qd[j] = arm.qd[j] + noise * gauss();
    Vec2 p4[4]; double phi[3];
    fk4(p4, phi);
    Vec2 eep = p4[3];

    if (mode == CAL) {
      cal_t_ += dt;
      const double Kp[3] = {120, 55, 12}, Kd[3] = {16, 7, 1.6};
      double tau[3], qdb[3];
      for (int j = 0; j < 3; ++j) {
        double qref = cal_q0_[j] + 0.4 * std::sin((1.1 + 0.4 * j) * cal_t_ + j);
        tau[j] = Kp[j] * (qref - arm.q[j]) - Kd[j] * noisy_qd[j];
        qdb[j] = arm.qd[j];
      }
      arm.step(tau, dt);
      double qdd[3];
      for (int j = 0; j < 3; ++j) qdd[j] = (arm.qd[j] - qdb[j]) / dt;
      ja.observe(qdd, tau, phi, qdb);
      if (static_cast<int>(cal_t_ * 500) % 5 == 0)
        cal.observe(arm.q, {eep.x + 0.002 * gauss(), eep.z + 0.002 * gauss()}, arm.base);
      if (cal_t_ > 6) { mode = WORK; next_object(); }
      return true;
    }

    // WEIGH: hold + excite; the grasp already did a CAUSAL covariance reset
    if (phase == WEIGH) {
      weigh_t_ += dt;
      if (weigh_t_ > 1.0) {
        double tff_post[3], uz[3] = {0, 0, 0}, qz[3] = {0, 0, 0};
        ja.torque(uz, phi, qz, tff_post);
        // estimate from the joint with the largest lever arm (best conditioning):
        // extra holding torque at joint j ~ m * g * (x_ee - x_joint_j)
        Vec2 jp[4]; double ph2[3];
        arm.fk(arm.q, jp, ph2);
        int bj = 0; double bl = 0;
        for (int j = 0; j < 3; ++j) {
          double lv = std::fabs(eep.x - jp[j].x);
          if (lv > bl) { bl = lv; bj = j; }
        }
        last_weigh_est = std::fabs(tff_post[bj] - tff_pre_[bj]) / (gmag * std::fmax(bl, 0.12));
        if (prog_L) prog_advance();
        else { phase = CARRY; seg_t_ = 0; best_ = 1e9; stall_ = 0; }
      }
    }

    if (prog_L && prog_done) return true;      // program finished: hold
    Vec2 tgt = prog_L ? prog_target(eep) : target(eep);
    Vec2 e{tgt.x - eep.x, tgt.z - eep.z};
    double dist = std::hypot(e.x, e.z);
    double spd = std::hypot(arm.qd[0], arm.qd[1], arm.qd[2]);
    seg_t_ += dt;

    if (phase != WEIGH && dist < 0.045 && spd < 0.35) {
      if (prog_L) {
        if (prog_terminal(eep, phi)) return true;
        // else: contact still to be made — keep controlling (press toward it)
      } else { on_terminal(eep, phi); return true; }
    }
    // single-demo frame ambiguity: an unreachable terminal whose fact carries
    // SIBLINGS resolves by the ledger policy (fork), not by halting (spec L5.1).
    // Checked immediately on an out-of-workspace target, and again on timeout.
    bool tgt_unreachable = std::hypot(tgt.x - arm.base.x, tgt.z - arm.base.z) > 0.98 ||
                           tgt.z < 0.0 || std::fabs(tgt.x) > 1.1;
    if (prog_L && !forked_seg_ && (tgt_unreachable || seg_t_ > 14) && try_fork()) return true;
    if (seg_t_ > 14) {
      if (retried_ < 1) { ++retried_; seg_t_ = 0; ja.init(); }
      else { do_halt("segment unreachable twice under current physics"); return false; }
    }

    // outer loop (identical structure to the validated test controller)
    if (dist < best_ - 0.005) { best_ = dist; stall_ = 0; }
    else if (++stall_ > 2500) {
      qh_[1] = -qh_[1] * 0.5 - 0.9; qh_[2] = -1.6 - qh_[2];
      stall_ = 0; ix_ = iz_ = 0;
    }
    ix_ = std::fmax(-0.15, std::fmin(0.15, ix_ + 1.5 * e.x * dt));
    iz_ = std::fmax(-0.15, std::fmin(0.15, iz_ + 1.5 * e.z * dt));
    double J[6];
    PlanarArm::jacobian(cal.th, arm.q, J);
    double vmag = std::fmin(0.7, 1.1 * std::sqrt(std::fmax(dist, 1e-9)));
    double vx = vmag * e.x / std::fmax(dist, 1e-9) + ix_;
    double vz = vmag * e.z / std::fmax(dist, 1e-9) + iz_;
    for (const auto& ob : obstacles) {  // potential-field avoidance
      double cxp = std::fmax(ob.x, std::fmin(eep.x, ob.x + ob.w));
      double czp = std::fmax(ob.z, std::fmin(eep.z, ob.z + ob.h));
      double dx = eep.x - cxp, dz = eep.z - czp, d = std::hypot(dx, dz);
      if (d < 1e-6) { dx = 0; dz = 1; d = 1e-6; }
      const double R = 0.20;
      // repulsion fades near the goal: with full strength, a target adjacent to
      // an obstacle creates an attraction/repulsion equilibrium outside the
      // terminal tolerance and the segment times out (observed)
      double goal_fade = std::fmin(1.0, dist / 0.30);
      if (d < R) {
        double k = 0.9 * goal_fade * (R - d) / R;
        vx += dx / d * k; vz += dz / d * k;
        // tangential swirl toward "over the top": pure radial repulsion has a
        // local minimum against a wall face (classic potential-field trap)
        double tx = -dz / d, tz = dx / d;
        if (tz < 0) { tx = -tx; tz = -tz; }
        vx += tx * k * 0.9; vz += tz * k * 0.9;
      }
    }
    double A = J[0]*J[0]+J[1]*J[1]+J[2]*J[2]+0.01, B = J[0]*J[3]+J[1]*J[4]+J[2]*J[5],
           C = J[3]*J[3]+J[4]*J[4]+J[5]*J[5]+0.01, det = A * C - B * B;
    double wx = (C * vx - B * vz) / det, wz = (-B * vx + A * vz) / det;
    double qd_des[3], pn[3];
    for (int j = 0; j < 3; ++j) qd_des[j] = J[j] * wx + J[3 + j] * wz;
    for (int j = 0; j < 3; ++j) pn[j] = 0.8 * (qh_[j] - arm.q[j]);
    double pjx = 0, pjz = 0;
    for (int j = 0; j < 3; ++j) { pjx += J[j] * pn[j]; pjz += J[3 + j] * pn[j]; }
    double nx = (C * pjx - B * pjz) / det, nz = (-B * pjx + A * pjz) / det;
    for (int j = 0; j < 3; ++j) qd_des[j] += pn[j] - (J[j] * nx + J[3 + j] * nz);

    // inner loop: velocity PI + supervisor gravity ff + uncertainty-gated dither
    const double Kv[3] = {16, 7, 1.6}, KiJ[3] = {40, 18, 4};
    double tff[3], uz2[3] = {0, 0, 0}, qz2[3] = {0, 0, 0};
    ja.torque(uz2, phi, qz2, tff);
    double ffs = ja.resEma < 0.3 ? 1.0 : 0.3 / ja.resEma;
    double dith = 0.35 * std::fmin(1.0, ja.resEma / 0.15);
    double tau[3], qdb[3];
    for (int j = 0; j < 3; ++j) {
      double qde = qd_des[j] + dith * std::sin((3.1 + j) * t + j) - noisy_qd[j];
      iw_[j] = std::fmax(-70.0, std::fmin(70.0, iw_[j] + KiJ[j] * qde * dt));
      tau[j] = Kv[j] * qde + iw_[j] + ffs * tff[j];
      qdb[j] = arm.qd[j];
    }
    double mx = std::fmax(std::fabs(tau[0]), std::fmax(std::fabs(tau[1]), std::fabs(tau[2])));
    bool sat = mx > 80.0;
    if (sat) for (int j = 0; j < 3; ++j) tau[j] *= 80.0 / mx;
    Vec2 F = ee_contact_f(eep);
    double fmagn = std::hypot(F.x, F.z);
    if (fmagn > 40) { F.x *= 40 / fmagn; F.z *= 40 / fmagn; }   // soft walls
    if (F.x != 0 || F.z != 0) contact_cool_ = 300;
    // exogenous-explained observations: active contact, its aftermath (the
    // impulse throws the arm into speeds outside the local model regime), or
    // speed beyond the declared model envelope |qd| <= 4 rad/s
    bool exo = contact_cool_ > 0 ||
               std::fmax(std::fabs(arm.qd[0]), std::fmax(std::fabs(arm.qd[1]), std::fabs(arm.qd[2]))) > 4.0;
    if (contact_cool_ > 0) --contact_cool_;
    arm_step_ext(tau, dt, F);
    if (grasped_ >= 0) {
      Vec2 e2 = arm.ee();
      objs[grasped_].p = {e2.x, e2.z - 0.02};
    }
    double qdd[3];
    for (int j = 0; j < 3; ++j) qdd[j] = (arm.qd[j] - qdb[j]) / dt;
    ja.observe(qdd, tau, phi, qdb, sat, exo);
    if (ja.pinned > 400) { do_halt("adaptation innovation unrecoverable — outside declared envelope"); return false; }
    return true;
  }

  int grasped() const { return grasped_; }
  double last_weigh_est = -1;

  // ---- program mode: execute a task COMPILED from a single demonstration ----
  // frames: 0=world, 1=EE, 2..5=objects, 6=platform (top-center origin)
  Ledger* prog_L = nullptr;                 // non-const: sibling forks append facts
  const TaskProgram* prog_P = nullptr;
  std::vector<std::pair<int, int>> prog_pairs;
  std::vector<uint64_t> prog_fact;          // live fact per segment (fork-updatable)
  size_t prog_seg = 0;
  int fmap_[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  bool prog_done = false;
  int prog_forks = 0;
  void load_program(Ledger* L, const TaskProgram* P,
                    const std::vector<std::pair<int, int>>& pairs,
                    const int* frame_map = nullptr) {
    for (int i = 0; i < 16; ++i) fmap_[i] = frame_map ? frame_map[i] : i;
    prog_L = L; prog_P = P;
    prog_pairs.clear();
    for (auto [a, b] : pairs)
      prog_pairs.push_back({a < 16 ? fmap_[a] : a, b < 16 ? fmap_[b] : b});
    prog_fact.clear();
    for (const auto& S : P->segs) prog_fact.push_back(S.terminal_fact);
    prog_seg = 0; prog_done = false; prog_forks = 0; forked_seg_ = false;
    mode = WORK; seg_t_ = 0; retried_ = 0; best_ = 1e9; stall_ = 0; staged_ = false;
    ix_ = iz_ = 0;
  }
  Vec2 frame_pos(int f) const {
    if (f == 0) return {0, 0};
    if (f == 1) return arm.ee();
    if (f >= 2 && f <= 5) return objs[f - 2].p;
    return {platform.x, platform.h};
  }
  // live evaluation of a contact pair (mirrors teach-time detection)
  bool contact_active(int bit) const {
    auto [fa, fb] = prog_pairs[bit];
    if (fa == 1 || fb == 1) {                     // grip pair
      int k = (fa == 1 ? fb : fa) - 2;
      return grasped_ == k;
    }
    if (fb == 6 || fa == 6) {                      // object resting/touching platform
      int k = (fb == 6 ? fa : fb) - 2;
      const auto& o = objs[k];
      return std::fabs(o.p.x - platform.x) < platform.w / 2 &&
             std::fabs(o.p.z - (platform.h + o.size / 2)) < 0.05;
    }
    const auto& a = objs[fa - 2], &b = objs[fb - 2];  // stack pair: a on top of b
    return std::fabs(a.p.x - b.p.x) < 0.09 &&
           std::fabs(a.p.z - (b.p.z + b.size / 2 + a.size / 2)) < 0.05;
  }

 private:
  Rng rng_;
  double cal_t_ = 0, cal_q0_[3];
  double iw_[3] = {0, 0, 0}, ix_ = 0, iz_ = 0, qh_[3] = {1.2, -0.9, -0.4};
  double best_ = 1e9, seg_t_ = 0, weigh_t_ = 0, tff_pre_[3] = {0, 0, 0};
  int stall_ = 0, retried_ = 0, grasped_ = -1, cur_ = 0, contact_cool_ = 0;
  bool staged_ = false, forked_seg_ = false;
  double press_ = 0;
  Vec2 weigh_tgt_{0, 0};

  double gauss() {
    double u1 = rng_.u01(), u2 = rng_.u01();
    return std::sqrt(-2.0 * std::log(std::fmax(u1, 1e-12))) * std::cos(6.283185307 * u2);
  }
  void fk4(Vec2 p[4], double phi[3]) const {
    Vec2 pt[4]; double ph[3];
    arm.fk(arm.q, pt, ph);
    for (int i = 0; i < 4; ++i) p[i] = pt[i];
    for (int i = 0; i < 3; ++i) phi[i] = ph[i];
  }
  Vec2 target(Vec2 eep) {
    Vec2 tg;
    if (phase == WEIGH) return weigh_tgt_;
    else if (phase == REACH) tg = {objs[cur_].p.x, objs[cur_].p.z + 0.02};
    else if (phase == CARRY) tg = {platform.x, platform.h + objs[cur_].size + 0.06};
    else return {arm.base.x + 0.55 * (platform.x > 0 ? -0.5 : 0.5), 0.75};
    // approach-from-above: a goal at the foot of an obstacle traps the direct
    // approach (avoidance vs attraction); stage through a waypoint above it
    for (const auto& ob : obstacles) {
      double hd = std::fmax(0.0, std::fmax(ob.x - tg.x, tg.x - (ob.x + ob.w)));
      if (hd < 0.25 && ob.z + ob.h > tg.z - 0.05) {
        // latch once we are above (hysteresis): without it the final descent
        // drops below the 'above' threshold and the target snaps back up
        if (std::fabs(eep.x - tg.x) < 0.12 && eep.z > tg.z + 0.12) staged_ = true;
        if (!staged_) return {tg.x, std::fmax(tg.z + 0.35, ob.z + ob.h + 0.18)};
      }
    }
    return tg;
  }
  Vec2 prog_target(Vec2 eep) {
    const Fact& f = prog_L->get(prog_fact[prog_seg]);
    int fr = (f.frame >= 0 && f.frame < 16) ? fmap_[f.frame] : f.frame;
    Vec2 fp = frame_pos(fr >= 2 ? fr : (fr == FRAME_EE ? 1 : 0));
    Vec2 tg{fp.x + f.value.p.x, std::fmax(0.02, fp.z + f.value.p.z - press_)};
    // reuse approach-from-above staging near obstacles
    for (const auto& ob : obstacles) {
      double hd = std::fmax(0.0, std::fmax(ob.x - tg.x, tg.x - (ob.x + ob.w)));
      if (hd < 0.25 && ob.z + ob.h > tg.z - 0.05) {
        if (std::fabs(eep.x - tg.x) < 0.12 && eep.z > tg.z + 0.12) staged_ = true;
        if (!staged_) return {tg.x, std::fmax(tg.z + 0.35, ob.z + ob.h + 0.18)};
      }
    }
    return tg;
  }
  // returns true when the tick is consumed (grasp/advance); false = keep control
  bool prog_terminal(Vec2 eep, const double phi[3]) {
    const SegProgram& S = prog_P->segs[prog_seg];
    if (S.grip == Grip::Close) {
      // the object to grasp is named by the segment's grip contact pair
      int k = -1;
      for (int b = 0; b < static_cast<int>(prog_pairs.size()); ++b)
        if (S.contact_to_make & (1u << b)) {
          auto [fa, fb] = prog_pairs[b];
          if (fa == 1 || fb == 1) { k = (fa == 1 ? fb : fa) - 2; break; }
        }
      if (k >= 0 && std::hypot(eep.x - objs[k].p.x, eep.z - objs[k].p.z) < 0.12) {
        grasped_ = k; objs[k].state = LabObject::Held; arm.payload = objs[k].mass;
        double uz[3] = {0, 0, 0}, qz[3] = {0, 0, 0};
        ja.torque(uz, phi, qz, tff_pre_);
        ja.init(); ja.resEma = std::fmax(ja.resEma, 0.8);
        weigh_t_ = 0; weigh_tgt_ = {eep.x, eep.z + 0.04};
        ++events;
        phase = WEIGH;              // weigh, then prog_advance() fires
        return true;
      }
      return false;  // grip would close on nothing: keep homing / retry via timeout
    }
    // non-grasp terminal: all to-be-made contacts must hold before advancing;
    // while one is missing, PRESS: lower the pose target gradually toward contact
    uint32_t need = S.contact_to_make;
    for (int b = 0; b < static_cast<int>(prog_pairs.size()); ++b)
      if ((need & (1u << b)) && !contact_active(b)) {
        press_ = std::fmin(press_ + 0.0004, 0.08);
        return false;
      }
    if (S.grip == Grip::Open && grasped_ >= 0) {
      auto& o = objs[grasped_];
      o.state = LabObject::Free; o.p = {eep.x, eep.z - 0.02}; o.v = {0, 0};
      grasped_ = -1; arm.payload = 0;
      ja.init(); ja.resEma = std::fmax(ja.resEma, 0.6);
      ++events;
    }
    prog_advance();
    return true;
  }
  bool try_fork() {
    const Fact& f = prog_L->get(prog_fact[prog_seg]);
    std::vector<int> ok;
    for (size_t i = 0; i < f.siblings.size(); ++i) {
      Vec2 fp = frame_pos(f.siblings[i]);
      Vec2 tg{fp.x + f.sibling_values[i].p.x, fp.z + f.sibling_values[i].p.z};
      if (std::hypot(tg.x - arm.base.x, tg.z - arm.base.z) < 0.95 &&
          tg.z > 0.02 && std::fabs(tg.x) < 1.05)
        ok.push_back(static_cast<int>(i));
    }
    if (ok.empty()) return false;
    Resolution res = prog_L->resolve(prog_fact[prog_seg], ok);
    prog_fact[prog_seg] = res.new_fact;
    forked_seg_ = true; ++prog_forks; ++events;
    seg_t_ = 0; best_ = 1e9; stall_ = 0; staged_ = false;
    return true;
  }
  void prog_advance() {
    ++prog_seg; forked_seg_ = false; press_ = 0;
    if (prog_seg >= prog_P->segs.size()) prog_done = true;
    phase = REACH;  // neutral (prog_target governs)
    seg_t_ = 0; retried_ = 0; best_ = 1e9; stall_ = 0; ix_ = iz_ = 0; staged_ = false;
  }
  void on_terminal(Vec2 eep, const double phi[3]) {
    if (phase == REACH) {
      auto& o = objs[cur_];
      if (std::hypot(eep.x - o.p.x, eep.z - o.p.z) < 0.11) {
        grasped_ = cur_; o.state = LabObject::Held; arm.payload = o.mass;
        double uz[3] = {0, 0, 0}, qz[3] = {0, 0, 0};
        ja.torque(uz, phi, qz, tff_pre_);   // capture BEFORE the causal reset
        ja.init(); ja.resEma = std::fmax(ja.resEma, 0.8);
        weigh_t_ = 0; weigh_tgt_ = {eep.x, eep.z + 0.04};
        ++events;
        phase = WEIGH;
      }
    } else if (phase == CARRY) {
      auto& o = objs[cur_];
      o.state = LabObject::Free; o.p = {eep.x, eep.z - 0.02}; o.v = {0, 0};
      grasped_ = -1; arm.payload = 0;
      o.delivered = true; o.pending_check = t + 1.2;
      ja.init(); ja.resEma = std::fmax(ja.resEma, 0.6);
      ++events;
      phase = RETREAT;
    } else if (phase == RETREAT) {
      next_object();
      return;
    }
    seg_t_ = 0; retried_ = 0; best_ = 1e9; stall_ = 0; ix_ = iz_ = 0; staged_ = false;
  }
  void next_object() {
    bool all = true;
    for (const auto& o : objs) all = all && o.delivered;
    if (all) scatter();
    for (int i = 0; i < 4; ++i)
      if (!objs[i].delivered) { cur_ = i; break; }
    phase = REACH; seg_t_ = 0; retried_ = 0; best_ = 1e9; stall_ = 0; staged_ = false;
  }
  void check_deliveries() {
    for (auto& o : objs) {
      // an obstacle erected over a resting object pops it to the top (solids
      // cannot interpenetrate; without this the arm dives into the wall for it)
      if (o.state == LabObject::Rest)
        for (const auto& ob : obstacles)
          if (o.p.x > ob.x && o.p.x < ob.x + ob.w && o.p.z < ob.z + ob.h) {
            o.p.z = ob.z + ob.h + o.size / 2; o.state = LabObject::Free; break;
          }
      if (o.state == LabObject::Rest && std::fabs(o.p.x) > 0.98) {  // rescue
        o.p = {rng_.uniform(0.3, 0.9) * (rng_.u01() < 0.5 ? -1 : 1), o.size / 2};
        o.v = {0, 0}; o.delivered = false;
      }
      if (o.pending_check > 0 && t > o.pending_check && o.state == LabObject::Rest) {
        o.pending_check = 0;
        bool on = std::fabs(o.p.x - platform.x) < platform.w / 2 + 0.02 && o.p.z > platform.h - 0.02;
        if (on) ++deliveries;
        else { o.delivered = false; ++misses; }
      }
    }
  }
  void obj_step(LabObject& o, double dt) {
    if (o.state != LabObject::Free) return;
    bool on_plat = std::fabs(o.p.x - platform.x) < platform.w / 2;
    double floor_z = (on_plat ? platform.h : 0) + o.size / 2;
    for (const auto& ob : obstacles)
      if (o.p.x > ob.x && o.p.x < ob.x + ob.w && o.p.z >= ob.z + ob.h * 0.6)
        floor_z = std::fmax(floor_z, ob.z + ob.h + o.size / 2);
    Vec2 g = field(o.p);
    o.v.x += g.x * dt; o.v.z += g.z * dt;
    o.p.x += o.v.x * dt; o.p.z += o.v.z * dt;
    if (o.p.z <= floor_z) {
      o.p.z = floor_z; o.v.z = 0;
      bool slip = slip_at(o.p.x);
      double mu = slip ? (o.shape == LabObject::Ball ? 0.02 : 0.08)
                       : (o.shape == LabObject::Ball ? 0.3 : 3.0);
      o.v.x += g.x * dt * (slip ? 1.0 : 0.2);
      double dec = mu * std::fabs(g.z) * dt;
      o.v.x = std::fabs(o.v.x) <= dec ? 0 : o.v.x - (o.v.x > 0 ? dec : -dec);
      if (o.v.x == 0) o.state = LabObject::Rest;
    }
  }
  Vec2 ee_contact_f(Vec2 eep) const {
    Vec2 F{0, 0};
    double J[6];
    PlanarArm::jacobian(arm.L, arm.q, J);
    double vex = J[0]*arm.qd[0]+J[1]*arm.qd[1]+J[2]*arm.qd[2];
    double vez = J[3]*arm.qd[0]+J[4]*arm.qd[1]+J[5]*arm.qd[2];
    // the floor is a solid too: without it the arm can be driven through z=0
    if (eep.z < 0.03) F.z += 600 * (0.03 - eep.z) - 40 * std::fmin(vez, 0.0);
    for (const auto& ob : obstacles) {
      if (eep.x <= ob.x || eep.x >= ob.x + ob.w || eep.z <= ob.z || eep.z >= ob.z + ob.h) continue;
      double pl = eep.x - ob.x, pr = ob.x + ob.w - eep.x, pb = eep.z - ob.z, pt = ob.z + ob.h - eep.z;
      double m = std::fmin(std::fmin(pl, pr), std::fmin(pb, pt));
      if (m == pl)      F.x -= 600 * pl + 40 * std::fmax(vex, 0.0);
      else if (m == pr) F.x += 600 * pr - 40 * std::fmin(vex, 0.0);
      else if (m == pb) F.z -= 600 * pb + 40 * std::fmax(vez, 0.0);
      else              F.z += 600 * pt - 40 * std::fmin(vez, 0.0);
    }
    return F;
  }
  void arm_step_ext(const double* tau, double dt, Vec2 F) {
    if (F.x == 0 && F.z == 0) { arm.step(tau, dt); return; }
    // map contact force into joint torques and fold into the command (the plant
    // has no ext-force input; adding J^T F to tau*gain^-1 would be wrong under
    // gain!=1, so we add it POST-gain by adjusting the command equivalently)
    double J[6];
    PlanarArm::jacobian(arm.L, arm.q, J);
    double tadj[3];
    for (int i = 0; i < 3; ++i)
      tadj[i] = tau[i] + (J[i] * F.x + J[3 + i] * F.z) / std::fmax(arm.gain[i], 1e-6);
    arm.step(tadj, dt);
  }
  void do_halt(const std::string& r) { halted = true; halt_reason = r; ++halts; }
};

}  // namespace usk
