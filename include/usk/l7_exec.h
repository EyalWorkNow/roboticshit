#pragma once
// L7 Constraint-Satisfying Execution + kinematic test world (USK_SPEC.md §4-L7/L8).
// The executive is a SOLVER, not a policy: per tick it steers along the geodesic
// toward the active terminal constraint (Eq. 5.18), monitors hold facts, and on a
// contradiction runs the ledger's deterministic policy: fork to a satisfied sibling
// and retry, else SAFE HALT (zero command) with the violated fact named. Every tick
// is stamped with the facts that licensed it (why()/replay, C5), and the command
// stream is hashed for bit-exact replay checks.
// ponytail: velocity-resolved kinematic EE (the QP + adaptive inner loop of §5.19-20
// need the real actuator path; they land with the rig). Same interfaces.
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "usk/l6_compiler.h"

namespace usk {

// ---------------- kinematic world (execution-side sim) ----------------
struct ContactPair { int fa, fb; double radius; bool is_grip; };

class KinematicWorld {
 public:
  SE3 ee{eye(), {0, 0, 0}};
  std::vector<SE3> obj;
  std::vector<ContactPair> pairs;
  double grip_range = 0.1;
  int grasped = -1;

  const SE3& pose(int frame) const {
    static const SE3 W{eye(), {0, 0, 0}};
    if (frame == FRAME_WORLD) return W;
    if (frame == FRAME_EE) return ee;
    return obj[frame - 2];
  }
  uint32_t contacts() const {
    uint32_t m = 0;
    for (int b = 0; b < static_cast<int>(pairs.size()); ++b) {
      const auto& p = pairs[b];
      if (p.is_grip) {
        int k = (p.fa == FRAME_EE ? p.fb : p.fa) - 2;
        if (grasped == k) m |= 1u << b;
      } else {
        Vec3 d = add(pose(p.fa).p, scale(pose(p.fb).p, -1.0));
        if (norm(d) < p.radius) m |= 1u << b;
      }
    }
    return m;
  }
  void step(const Twist& cmd, double dt) {
    ee = se3_mul(ee, se3_exp({scale(cmd.w, dt), scale(cmd.v, dt)}));
    if (grasped >= 0) obj[grasped] = se3_mul(ee, grasp_rel_);
  }
  bool grip_close() {
    for (int k = 0; k < static_cast<int>(obj.size()); ++k) {
      Vec3 d = add(ee.p, scale(obj[k].p, -1.0));
      if (norm(d) < grip_range) {
        grasped = k;
        grasp_rel_ = se3_mul(se3_inv(ee), obj[k]);
        return true;
      }
    }
    return false;
  }
  void grip_open() { grasped = -1; }
  void force_detach() { grasped = -1; }  // slip injection (tests)

 private:
  SE3 grasp_rel_{eye(), {0, 0, 0}};
};

// ---------------- executive ----------------
struct Stamp { int tick, seg; uint64_t terminal_fact; double rho; };

struct ExecResult {
  enum Status { Success, Halted, Refused } status;
  uint64_t violated_fact = 0;
  std::string reason;
  std::vector<Stamp> stamps;
  uint64_t cmd_hash = 0;       // FNV-1a over the command stream (replay gate)
  int ticks = 0;
  int forks = 0;
};

struct ExecConfig {
  double dt = 0.01, gain = 3.0, w_max = 1.0, v_max = 0.5;
  int seg_timeout = 3000, hold_persist = 20, max_forks = 2;
};

namespace l7detail {
inline double dev(const SE3& A, const SE3& B) {
  Twist d = se3_log(se3_mul(se3_inv(A), B));
  return std::fmax(norm(d.w), norm(d.v));
}
inline void hash_cmd(uint64_t& h, const Twist& c) {
  const double vals[6] = {c.w.x, c.w.y, c.w.z, c.v.x, c.v.y, c.v.z};
  for (double v : vals) {
    uint64_t bits;
    std::memcpy(&bits, &v, 8);
    for (int i = 0; i < 8; ++i) { h ^= (bits >> (8 * i)) & 0xFF; h *= 1099511628211ull; }
  }
}
}  // namespace l7detail

inline ExecResult l7_execute(const TaskProgram& P0, KinematicWorld& W, Ledger& L,
                             const ExecConfig& cfg = {}) {
  ExecResult R;
  R.status = ExecResult::Success;
  R.cmd_hash = 1469598103934665603ull;  // FNV offset basis
  TaskProgram P = P0;                    // fork rewrites terminal facts locally
  if (P.max_frame >= 2 && P.max_frame - 2 >= static_cast<int>(W.obj.size())) {
    R.status = ExecResult::Refused;
    R.reason = "scene lacks frame obj" + std::to_string(P.max_frame - 2);
    return R;
  }

  for (size_t s = 0; s < P.segs.size(); ++s) {
    SegProgram& S = P.segs[s];
    uint32_t at_start = W.contacts();
    uint32_t required = S.contact_to_make & ~at_start;
    int seg_tick = 0, hold_bad = 0, forks_here = 0;

    while (true) {
      const Fact& tf = L.get(S.terminal_fact);
      SE3 target = se3_mul(W.pose(tf.frame), tf.value);
      double d = l7detail::dev(W.ee, target);
      double rho = S.eps - d;
      R.stamps.push_back({R.ticks, static_cast<int>(s), S.terminal_fact, rho});

      // hold-fact monitors (grasp etc.), persistence-gated
      bool contradiction = false;
      uint64_t bad_fact = 0;
      for (uint64_t h : S.hold_facts) {
        const Fact& hf = L.get(h);
        SE3 rel = se3_mul(se3_inv(W.pose(hf.frame)), W.pose(hf.subject));
        // a hold configuration was CREATED under the terminal clause's slack, so
        // the monitor cannot demand better than that slack (2x margin)
        if (l7detail::dev(rel, hf.value) > std::fmax(10.0 * hf.tol, 2.0 * S.eps)) {
          if (++hold_bad >= cfg.hold_persist) { contradiction = true; bad_fact = h; }
        } else {
          hold_bad = 0;
        }
      }
      bool timeout = ++seg_tick > cfg.seg_timeout;
      if (timeout) { contradiction = true; bad_fact = S.terminal_fact; }

      if (contradiction) {
        // evaluate siblings against the LIVE scene, hand the ledger the evidence
        const Fact& vf = L.get(bad_fact);
        std::vector<int> satisfied;
        for (size_t i = 0; i < vf.siblings.size(); ++i) {
          SE3 sib_target = se3_mul(W.pose(vf.siblings[i]), vf.sibling_values[i]);
          if (l7detail::dev(W.ee, sib_target) < 2.0 * S.eps + 1e-9 ||
              vf.kind == InvKind::TerminalRelPose)  // terminal: sibling reachable = viable
            satisfied.push_back(static_cast<int>(i));
        }
        Resolution res = L.resolve(bad_fact, satisfied);
        if (res.kind == ResolutionKind::ForkToSibling && forks_here < cfg.max_forks) {
          if (bad_fact == S.terminal_fact) S.terminal_fact = res.new_fact;
          ++forks_here;
          ++R.forks;
          seg_tick = 0;
          hold_bad = 0;
          continue;
        }
        // SAFE HALT: zero command, named cause, never extrapolate (§4-L8)
        l7detail::hash_cmd(R.cmd_hash, {{0, 0, 0}, {0, 0, 0}});
        R.status = ExecResult::Halted;
        R.violated_fact = bad_fact;
        R.reason = res.report;
        return R;
      }

      if (rho >= 0) {  // terminal clause satisfied: grip action, contact check, advance
        if (S.grip == Grip::Close && !W.grip_close()) {
          l7detail::hash_cmd(R.cmd_hash, {{0, 0, 0}, {0, 0, 0}});
          R.status = ExecResult::Halted;
          R.violated_fact = S.terminal_fact;
          R.reason = "grip closed on nothing: fact " + std::to_string(S.terminal_fact);
          return R;
        }
        if ((W.contacts() & required) == required) {
          if (S.grip == Grip::Open) W.grip_open();
          break;  // next segment
        }
        // reached the pose but the expected contact is absent: treat as violation
        // on the next iterations via timeout (the world disagrees with the fact)
      }

      Twist e = se3_log(se3_mul(se3_inv(W.ee), target));
      Twist cmd{scale(e.w, cfg.gain), scale(e.v, cfg.gain)};
      double wn = norm(cmd.w), vn = norm(cmd.v);
      if (wn > cfg.w_max) cmd.w = scale(cmd.w, cfg.w_max / wn);
      if (vn > cfg.v_max) cmd.v = scale(cmd.v, cfg.v_max / vn);
      l7detail::hash_cmd(R.cmd_hash, cmd);
      W.step(cmd, cfg.dt);
      ++R.ticks;
    }
  }
  return R;
}

// why(): the facts that licensed the command at a given tick (C5 audit surface)
inline const Stamp* l7_why(const ExecResult& r, int tick) {
  for (const auto& s : r.stamps)
    if (s.tick == tick) return &s;
  return nullptr;
}

}  // namespace usk
