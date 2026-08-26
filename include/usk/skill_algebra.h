// skill_algebra.h — SKILLS AS COMPOSABLE OBJECTS (MASTER_PLAN phase E).
//
// A skill is a taught, compiled, frame-relative program plus its ledger and
// an envelope summary. The algebra:
//   seq(A, B)          — run A then B; frames COMPOSE the state (B's frames
//                        resolve against the world A left behind)
//   retarget(A, map)   — substitute frame bindings at execution time; the
//                        ledger is never edited (append-only discipline)
//   transfer3d(A, ...) — execute a 2-D-taught skill on the 3-D torque arm:
//                        the program's in-plane clauses resolve in the
//                        vertical plane through each frame's azimuth, and the
//                        yaw axis carries the plane to the target. Frames are
//                        the transferable substance; the body is a detail.
// Envelope propagation: a composite's tolerance summary is the minimum of
// its parts' (the weakest clause governs).
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "usk/arm3d.h"
#include "usk/arm_teach.h"

namespace usk {

struct SkillMeta {
  std::string name;
  double eps_min = 1e9;        // weakest clause tolerance (envelope summary)
};

inline SkillMeta skill_meta(const std::string& name, const TaughtTask& T) {
  SkillMeta m;
  m.name = name;
  for (const auto& S : T.compiled.program.segs) m.eps_min = std::fmin(m.eps_min, S.eps);
  return m;
}

// ---- seq: run A then B on one lab; frames make the composition semantic ----
inline bool skill_seq_execute(ArmLab& L, const TaughtTask& A, const TaughtTask& B,
                              double dt, double budget_s) {
  L.load_program(const_cast<Ledger*>(&A.ledger), &A.compiled.program, A.pairs);
  int n = static_cast<int>(budget_s / dt);
  int i = 0;
  for (; i < n && !L.prog_done && !L.halted; ++i) L.step(dt);
  if (!L.prog_done || L.halted) return false;
  L.load_program(const_cast<Ledger*>(&B.ledger), &B.compiled.program, B.pairs);
  for (; i < 2 * n && !L.prog_done && !L.halted; ++i) L.step(dt);
  return L.prog_done && !L.halted;
}

// ---- retarget: execution-time frame substitution ----
inline bool skill_retarget_execute(ArmLab& L, const TaughtTask& A,
                                   const int frame_map[16], double dt,
                                   double budget_s) {
  L.load_program(const_cast<Ledger*>(&A.ledger), &A.compiled.program, A.pairs,
                 frame_map);
  int n = static_cast<int>(budget_s / dt);
  for (int i = 0; i < n && !L.prog_done && !L.halted; ++i) L.step(dt);
  return L.prog_done && !L.halted;
}

// ---- transfer3d: the 2-D skill on the 3-D torque arm ----
// A minimal, honest 3-D world: objects and a platform on the floor; the arm
// is the identified Arm3D (torque control, GlobalDyn feedforward); grasping
// is proximity-attach (the physical-grasp variant lives in arm3d_lab — this
// executor isolates the TRANSFER claim: frame-relative clauses carry across
// embodiment).
struct World3 {
  struct Obj {
    Vec3d p;
    double mass, size;
    bool held = false;
  };
  std::vector<Obj> objs;
  Vec3d platform{0.6, 0.4, 0.0};
  double plat_h = 0.12, plat_r = 0.16;
};

class Transfer3D {
 public:
  Transfer3D(World3* W) : W_(W) {}

  // frame id -> 3-D anchor position (same numbering as the 2-D lab:
  // 0 world, 1 EE, 2.. objects, 6 platform top)
  Vec3d frame_pos(int fr, const Arm3D& A) const {
    if (fr == 6) return {W_->platform.x, W_->platform.y, W_->plat_h};
    if (fr >= 2 && fr - 2 < static_cast<int>(W_->objs.size())) {
      const auto& o = W_->objs[fr - 2];
      return o.p;
    }
    if (fr == 1) return const_cast<Arm3D&>(A).ee_world();
    return {0, 0, 0};
  }

  // execute the program; returns success
  bool run(Arm3D& A, GlobalDyn& G, const TaughtTask& T, double dt,
           double budget_s) {
    const TaskProgram& P = T.compiled.program;
    size_t seg = 0;
    int held = -1;
    double iw[3] = {0, 0, 0}, iw0 = 0, seg_t = 0;
    int n = static_cast<int>(budget_s / dt);
    for (int i = 0; i < n && seg < P.segs.size(); ++i) {
      const SegProgram& S = P.segs[seg];
      const Fact& f = T.ledger.get(S.terminal_fact);
      Vec3d fp = frame_pos(f.frame, A);
      // the 2-D clause lives in the vertical plane through the frame's
      // azimuth: radial offset = value.p.x, height offset = value.p.z
      double az = std::atan2(fp.y, fp.x);
      double r_t = std::hypot(fp.x, fp.y) + f.value.p.x;
      double z_t = std::fmax(0.05, fp.z + f.value.p.z);
      // 2-D x-offsets map to RADIAL offsets in 3-D, and can land outside the
      // reachable annulus in either direction (fold-to-zero retreats, or
      // far-side hovers at r=1.21 > reach 1.03 — gate-caught): clamp. The
      // clause's intent (be clear of / near the frame) survives the clamp.
      if (r_t < 0.35) r_t = 0.35;
      if (r_t > 0.92) r_t = 0.92;
      if (z_t > 0.85) z_t = 0.85;
      // grip segments target the object itself
      if (S.grip == Grip::Close) {
        int k = grip_object(S, T.pairs);
        if (k >= 0 && k < static_cast<int>(W_->objs.size())) {
          const auto& o = W_->objs[k];
          az = std::atan2(o.p.y, o.p.x);
          r_t = std::hypot(o.p.x, o.p.y);
          z_t = o.p.z + 0.02;
        }
      }
      step_ctrl(A, G, az, r_t, z_t, iw, iw0, dt, held);
      seg_t += dt;
      // held object rides the EE
      if (held >= 0) {
        Vec3d e = A.ee_world();
        W_->objs[held].p = {e.x, e.y, e.z - 0.03};
      }
      // terminal check
      Vec3d e = A.ee_world();
      double dev = std::hypot(std::hypot(e.x, e.y) - r_t, e.z - z_t);
      double daz = std::atan2(std::sin(az - A.q0), std::cos(az - A.q0));
      if (dev < std::fmax(S.eps, 0.05) && std::fabs(daz) < 0.06) {
        if (S.grip == Grip::Close) {
          int k = grip_object(S, T.pairs);
          if (k >= 0) {
            held = k;
            W_->objs[k].held = true;
            A.pl.payload = W_->objs[k].mass;
          }
        } else if (S.grip == Grip::Open && held >= 0) {
          auto& o = W_->objs[held];
          o.held = false;
          // settle onto whatever is below (platform or floor)
          double base = 0.0;
          if (std::hypot(o.p.x - W_->platform.x, o.p.y - W_->platform.y) <
              W_->plat_r)
            base = W_->plat_h;
          o.p.z = base + o.size / 2;
          held = -1;
          A.pl.payload = 0;
        }
        ++seg;
        seg_t = 0;
      }
      if (seg_t > 25.0) {
        std::printf("    [transfer3d stuck] seg %zu/%zu grip=%d frame=%d "
                    "tgt(r=%.2f,z=%.2f,az=%.2f) ee(r=%.2f,z=%.2f) q0=%.2f\n",
                    seg, P.segs.size(), int(S.grip), f.frame, r_t, z_t, az,
                    std::hypot(e.x, e.y), e.z, A.q0);
        return false;
      }
    }
    return seg == P.segs.size();
  }

 private:
  static int grip_object(const SegProgram& S,
                         const std::vector<std::pair<int, int>>& pairs) {
    for (int b = 0; b < static_cast<int>(pairs.size()); ++b)
      if (S.contact_to_make & (1u << b)) {
        auto [fa, fb] = pairs[b];
        if (fa == 1 || fb == 1) return (fa == 1 ? fb : fa) - 2;
      }
    return -1;
  }

  void step_ctrl(Arm3D& A, GlobalDyn& G, double az, double r_t, double z_t,
                 double* iw, double& iw0, double dt, int held) {
    (void)held;
    // yaw: PI toward the azimuth
    double az_err = std::atan2(std::sin(az - A.q0), std::cos(az - A.q0));
    if (std::fabs(az_err) < 0.5) iw0 = std::fmax(-22.0, std::fmin(22.0, iw0 + 9.0 * az_err * dt));
    else iw0 *= 0.995;
    double tau0 = std::fmax(-40.0, std::fmin(40.0, 26.0 * az_err + iw0 - 14.0 * A.qd0));
    // in-plane: resolved-rate toward (r_t, z_t) with identified feedforward
    Vec2 ee = A.pl.ee();
    double er = r_t - ee.x, ez = z_t - ee.z;
    double d = std::hypot(er, ez);
    double v = std::fmin(0.5, 1.6 * d);
    Vec2 p4[4];
    double phi[3];
    A.pl.fk(A.pl.q, p4, phi);
    double Jr[3], Jz[3];
    for (int j = 0; j < 3; ++j) {
      Jr[j] = 0;
      Jz[j] = 0;
      for (int i2 = j; i2 < 3; ++i2) {
        Jr[j] += -A.pl.L[i2] * std::sin(phi[i2]);
        Jz[j] += A.pl.L[i2] * std::cos(phi[i2]);
      }
    }
    double qd_des[3], Aq = 0.01, B = 0, C2 = 0.01;
    for (int j = 0; j < 3; ++j) {
      Aq += Jr[j] * Jr[j];
      B += Jr[j] * Jz[j];
      C2 += Jz[j] * Jz[j];
    }
    double det = Aq * C2 - B * B;
    double vr = (d > 1e-9) ? v * er / d : 0, vz = (d > 1e-9) ? v * ez / d : 0;
    double wr = (C2 * vr - B * vz) / det, wz = (-B * vr + Aq * vz) / det;
    for (int j = 0; j < 3; ++j) qd_des[j] = Jr[j] * wr + Jz[j] * wz;
    double qdd_des[3], tau[3];
    for (int j = 0; j < 3; ++j) qdd_des[j] = 8.0 * (qd_des[j] - A.pl.qd[j]);
    G.feedforward(A.pl.q, A.pl.qd, qdd_des, tau);
    for (int j = 0; j < 3; ++j) {
      iw[j] = std::fmax(-25.0, std::fmin(25.0, iw[j] + 10.0 * (qd_des[j] - A.pl.qd[j]) * dt));
      tau[j] += 3.5 * (qd_des[j] - A.pl.qd[j]) + iw[j];
      tau[j] = std::fmax(-80.0, std::fmin(80.0, tau[j]));
    }
    double qdb[3] = {A.pl.qd[0], A.pl.qd[1], A.pl.qd[2]};
    A.step(tau0, tau, dt);
    double qdd[3];
    for (int j = 0; j < 3; ++j) qdd[j] = (A.pl.qd[j] - qdb[j]) / dt;
    G.observe(tau, A.pl.q, A.pl.qd, qdd, false, std::fabs(A.qd0) > 1.0,
              A.pl.payload > 0);
  }

  World3* W_;
};

}  // namespace usk
