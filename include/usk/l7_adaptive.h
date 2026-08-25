#pragma once
// L7 dynamic-plant executive + adaptive inner loop, host reference (USK_SPEC.md
// §4-L7, Eq. 5.20 simplified to the identifiable translation channel).
// DynamicWorld: floating-base end-effector driven by WRENCH commands under real,
// MUTABLE physics — mass (payload attaches on grasp), gravity vector, actuator
// gain, viscous drag. Rotation stays velocity-resolved (ponytail: 6D inertia
// identification lands with the rig; translation is where the physics story is).
// AdaptiveCtl: online RLS identification of a = alpha*F + g - beta*v with a
// projection envelope on alpha; an estimate pinned at the boundary means the plant
// left the declared envelope (§8) => SAFE HALT, never extrapolation.
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "usk/l6_compiler.h"
#include "usk/l7_exec.h"

namespace usk {

class DynamicWorld : public KinematicWorld {
 public:
  Vec3 vel{0, 0, 0};                 // EE linear velocity, world frame
  double base_mass = 2.0;
  std::vector<double> obj_mass;      // payload per object (adds on grasp)
  double gain = 1.0;                 // actuator effectiveness (unknown to controller)
  double drag = 0.5;                 // viscous, N per m/s
  Vec3 gravity{0, 0, -9.81};
  Vec3 wind{0, 0, 0};                // constant disturbance accel — absorbed by the
                                     // controller's gravity-bias estimate g_hat

  double total_mass() const {
    return base_mass + (grasped >= 0 ? obj_mass[grasped] : 0.0);
  }
  double alpha_true() const { return gain / total_mass(); }

  // F: commanded force, world frame; omega: commanded body angular velocity
  void step_dyn(const Vec3& F, const Vec3& omega, double dt) {
    double m = total_mass();
    Vec3 a = add(add(add(scale(F, gain / m), gravity), wind), scale(vel, -drag / m));
    vel = add(vel, scale(a, dt));
    ee.p = add(ee.p, scale(vel, dt));
    ee.R = matmul(ee.R, so3_exp(scale(omega, dt)));
    if (grasped >= 0) {
      SE3 rel = grasp_rel();
      obj[grasped] = se3_mul(ee, rel);
    }
  }

  // expose the grasp offset (base class keeps it private; re-derive)
  SE3 grasp_rel() const {
    return grasped >= 0 ? se3_mul(se3_inv(ee_at_grasp_), obj_at_grasp_)
                        : SE3{eye(), {0, 0, 0}};
  }
  bool grip_close_dyn() {
    if (!grip_close()) return false;
    ee_at_grasp_ = ee;
    obj_at_grasp_ = obj[grasped];
    return true;
  }

 private:
  SE3 ee_at_grasp_{eye(), {0, 0, 0}}, obj_at_grasp_{eye(), {0, 0, 0}};
};

// Online plant identification + control on a = alpha*F + g - beta*v.
// theta = [alpha, g_x, g_y, g_z, beta]; scalar RLS rows, one per axis per tick.
struct AdaptiveCtl {
  double th[5] = {0.8, 0, 0, 0, 0};  // deliberately wrong init: adaptation is the demo
  double P[25] = {};
  double alpha_min = 0.05, alpha_max = 5.0;  // the §8 envelope for this channel
  int pinned = 0;
  // innovation-breach covariance reset (§4-L1): a residual far beyond the running
  // scale means the PLANT changed — re-open the covariance so adaptation is fast
  // again instead of crawling out of a collapsed P. The threshold is NOISE-SCALED:
  // a fixed threshold either misses changes (too high) or reset-storms under
  // measurement noise (too low); 8x the residual EMA tracks the actual noise floor.
  double reset_floor = 0.3;   // m/s^2, minimum threshold
  double res_ema = 0.2;       // running |residual| scale
  int reset_cooldown = 0;

  void init(double p0 = 50.0) {
    for (int i = 0; i < 25; ++i) P[i] = 0;
    for (int i = 0; i < 5; ++i) P[i * 5 + i] = p0;
  }
  void rls_row(double y, const double phi[5], double lambda = 0.995) {
    double Pphi[5], denom = lambda;
    for (int i = 0; i < 5; ++i) {
      Pphi[i] = 0;
      for (int j = 0; j < 5; ++j) Pphi[i] += P[i * 5 + j] * phi[j];
      denom += phi[i] * Pphi[i];
    }
    double err = y;
    for (int i = 0; i < 5; ++i) err -= th[i] * phi[i];
    for (int i = 0; i < 5; ++i) th[i] += Pphi[i] / denom * err;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) P[i * 5 + j] = (P[i * 5 + j] - Pphi[i] * Pphi[j] / denom) / lambda;
  }
  void observe(const Vec3& a, const Vec3& F, const Vec3& v) {
    const double av[3] = {a.x, a.y, a.z}, Fv[3] = {F.x, F.y, F.z}, vv[3] = {v.x, v.y, v.z};
    if (reset_cooldown > 0) --reset_cooldown;
    for (int i = 0; i < 3; ++i) {
      double phi[5] = {Fv[i], i == 0 ? 1.0 : 0.0, i == 1 ? 1.0 : 0.0, i == 2 ? 1.0 : 0.0,
                       -vv[i]};
      double pred = 0;
      for (int j = 0; j < 5; ++j) pred += th[j] * phi[j];
      double err = std::fabs(av[i] - pred);
      if (err > std::fmax(reset_floor, 8.0 * res_ema) && reset_cooldown == 0) {
        init();
        reset_cooldown = 25;
      }
      res_ema = 0.995 * res_ema + 0.005 * err;
      rls_row(av[i], phi);
    }
    if (th[0] < alpha_min || th[0] > alpha_max) ++pinned; else pinned = 0;
  }
  Vec3 force(const Vec3& u_des, const Vec3& v) {  // F = (u - g_hat + beta_hat v)/alpha_hat
    double al = th[0] < alpha_min ? alpha_min : (th[0] > alpha_max ? alpha_max : th[0]);
    Vec3 g{th[1], th[2], th[3]};
    return scale(add(add(u_des, scale(g, -1.0)), scale(v, th[4])), 1.0 / al);
  }
};

struct DynTraceRow {
  int tick, seg, grasped;
  float ee[3], o0[3], o1[3];
  float verr, alpha_est, alpha_true, gz_est, rho;
};

struct DynConfig {
  double dt = 0.005, kp = 2.5, kv = 6.0, w_gain = 3.0, w_max = 1.5, v_max = 0.5;
  // persistent-excitation dither on the force channel: without it, steady carries
  // have F ~ const (gravity comp) and alpha/g become unidentifiable (the babbling
  // prior of L1, carried into execution); fades out near the target
  double dither = 0.6;
  double vel_noise = 0.0;    // velocity measurement noise sigma (m/s); the identifier
                             // sees differentiated noise on accel — the EMA gate absorbs it
  uint64_t noise_seed = 12345;
  int seg_timeout = 12000, hold_persist = 40, pin_limit = 300, trace_every = 4;
};

struct DynResult {
  ExecResult::Status status;
  uint64_t violated_fact = 0;
  std::string reason;
  int ticks = 0;
  std::vector<DynTraceRow> trace;
};

// event_at(tick): mutate the world mid-execution (the "variable physics" hook);
// runs every tick before dynamics.
inline DynResult l7_execute_dynamic(const TaskProgram& P0, DynamicWorld& W, Ledger& L,
                                    const std::function<void(int, DynamicWorld&)>& event_at,
                                    const DynConfig& cfg = {}) {
  DynResult R;
  R.status = ExecResult::Success;
  AdaptiveCtl ctl;
  ctl.init();
  TaskProgram P = P0;
  Rng nrng(cfg.noise_seed);
  auto gauss = [&]() {
    double u1 = nrng.u01(), u2 = nrng.u01();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  };
  auto v_meas = [&]() {
    return add(W.vel, scale(Vec3{gauss(), gauss(), gauss()}, cfg.vel_noise));
  };

  auto trace_row = [&](int seg, double verr, double rho) {
    if (R.ticks % cfg.trace_every) return;
    DynTraceRow r{};
    r.tick = R.ticks; r.seg = seg; r.grasped = W.grasped;
    r.ee[0] = W.ee.p.x; r.ee[1] = W.ee.p.y; r.ee[2] = W.ee.p.z;
    r.o0[0] = W.obj[0].p.x; r.o0[1] = W.obj[0].p.y; r.o0[2] = W.obj[0].p.z;
    r.o1[0] = W.obj[1].p.x; r.o1[1] = W.obj[1].p.y; r.o1[2] = W.obj[1].p.z;
    r.verr = static_cast<float>(verr);
    r.alpha_est = static_cast<float>(ctl.th[0]);
    r.alpha_true = static_cast<float>(W.alpha_true());
    r.gz_est = static_cast<float>(ctl.th[3]);
    r.rho = static_cast<float>(rho);
    R.trace.push_back(r);
  };

  for (size_t s = 0; s < P.segs.size(); ++s) {
    SegProgram& S = P.segs[s];
    uint32_t required = S.contact_to_make & ~W.contacts();
    int seg_tick = 0, hold_bad = 0;

    while (true) {
      event_at(R.ticks, W);
      const Fact& tf = L.get(S.terminal_fact);
      SE3 target = se3_mul(W.pose(tf.frame), tf.value);
      double d = l7detail::dev(W.ee, target);
      double rho = S.eps - d;

      // contradiction sources: hold monitors, timeout, adaptation out of envelope
      bool contradiction = false;
      uint64_t bad = 0;
      std::string extra;
      for (uint64_t h : S.hold_facts) {
        const Fact& hf = L.get(h);
        SE3 rel = se3_mul(se3_inv(W.pose(hf.frame)), W.pose(hf.subject));
        if (l7detail::dev(rel, hf.value) > std::fmax(10.0 * hf.tol, 2.0 * S.eps)) {
          if (++hold_bad >= cfg.hold_persist) { contradiction = true; bad = h; }
        } else hold_bad = 0;
      }
      if (++seg_tick > cfg.seg_timeout) { contradiction = true; bad = S.terminal_fact; }
      if (ctl.pinned > cfg.pin_limit) {
        contradiction = true;
        bad = S.terminal_fact;
        extra = "adaptation at projection boundary: plant left the declared envelope "
                "(alpha outside [" + std::to_string(ctl.alpha_min) + ", " +
                std::to_string(ctl.alpha_max) + "]); ";
      }
      if (contradiction) {
        Resolution res = L.resolve(bad, {});
        R.status = ExecResult::Halted;
        R.violated_fact = bad;
        R.reason = extra + res.report;
        // SAFE HALT: command exactly gravity-cancel via current estimate? NO —
        // outside the envelope the estimate is untrusted; zero force (never
        // extrapolate). The body coasts under true physics; that is honest.
        trace_row(static_cast<int>(s), 0, rho);
        return R;
      }

      if (rho >= 0 && norm(W.vel) < 0.05) {
        if (S.grip == Grip::Close && !W.grip_close_dyn()) {
          R.status = ExecResult::Halted;
          R.violated_fact = S.terminal_fact;
          R.reason = "grip closed on nothing: fact " + std::to_string(S.terminal_fact);
          return R;
        }
        if ((W.contacts() & required) == required) {
          if (S.grip == Grip::Open) W.grip_open();
          break;
        }
      }

      // outer geodesic reference (Eq. 5.18) -> velocity -> adaptive force inner loop
      Twist e = se3_log(se3_mul(se3_inv(W.ee), target));
      Vec3 v_des = matvec(W.ee.R, scale(e.v, cfg.kp));
      double vn = norm(v_des);
      if (vn > cfg.v_max) v_des = scale(v_des, cfg.v_max / vn);
      Vec3 omega = scale(e.w, cfg.w_gain);
      double wn = norm(omega);
      if (wn > cfg.w_max) omega = scale(omega, cfg.w_max / wn);

      // the controller sees only the MEASURED velocity (noise per cfg.vel_noise)
      Vec3 vm = v_meas();
      Vec3 u = scale(add(v_des, scale(vm, -1.0)), cfg.kv);
      double ts = R.ticks * cfg.dt;
      double fade = std::fmin(1.0, d / 0.1);  // excitation off within 10 cm of target
      u = add(u, scale(Vec3{std::sin(3.1 * ts), std::sin(4.3 * ts + 1.0),
                            std::sin(5.7 * ts + 2.0)},
                       cfg.dither * fade));
      Vec3 F = ctl.force(u, vm);
      Vec3 v_before = W.vel;
      W.step_dyn(F, omega, cfg.dt);
      Vec3 vm_new = v_meas();
      Vec3 a_meas = scale(add(vm_new, scale(vm, -1.0)), 1.0 / cfg.dt);
      ctl.observe(a_meas, F, vm);

      trace_row(static_cast<int>(s), norm(add(v_des, scale(v_before, -1.0))), rho);
      ++R.ticks;
    }
  }
  return R;
}

}  // namespace usk
