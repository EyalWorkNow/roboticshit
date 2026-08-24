#pragma once
// L4 Invariant Extraction, host reference (USK_SPEC.md §4-L4).
// Single-demonstration pipeline:
//   1. segmentation: contact-set changes + speed minima with hysteresis, short merge
//   2. constancy invariants: a MOVING subject whose pose is constant in frame F
//      during a segment => F is that quantity's constraint frame (grasp detection)
//   3. terminal invariants: end-of-segment relative pose, frame chosen by the
//      deterministic preference order contact > object > world; every candidate
//      that is stationary relative to the primary during the segment is recorded
//      as an AMBIGUOUS SIBLING — one demo cannot distinguish them (§4-L4.3c) and
//      pretending otherwise would be a hallucinated capability.
// ponytail: curvature/torsion path-shape invariants deferred until execution (L7)
// consumes path shape; terminal + constancy invariants are what L6 compiles first.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "usk/se3.h"

namespace usk {

// Frame ids: 0 = world, 1 = end-effector, 2+k = object k.
constexpr int FRAME_WORLD = 0;
constexpr int FRAME_EE = 1;
inline int frame_obj(int k) { return 2 + k; }

struct DemoTrace {
  double dt;
  std::vector<SE3> ee;                    // [T]
  std::vector<std::vector<SE3>> obj;      // [n_obj][T]
  std::vector<uint32_t> contacts;         // [T] bitmask; bit b = contact pair b active
  // contact pair -> the two frame ids it involves
  std::vector<std::pair<int, int>> contact_frames;
  int T() const { return static_cast<int>(ee.size()); }
  int n_obj() const { return static_cast<int>(obj.size()); }
  const SE3& pose(int frame, int t) const {
    static const SE3 W{eye(), {0, 0, 0}};
    if (frame == FRAME_WORLD) return W;
    if (frame == FRAME_EE) return ee[t];
    return obj[frame - 2][t];
  }
};

struct Segment {
  int t0, t1;                  // [t0, t1)
  uint32_t contacts_at_end;    // made-at-boundary if any, else standing (frame pref)
  uint32_t contacts_made;      // ONLY contacts created at the boundary (grip actions)
};

enum class InvKind { TerminalRelPose, ConstantRelPose };

struct Invariant {
  InvKind kind;
  int subject;                 // frame whose pose is constrained
  int frame;                   // primary reference frame (deterministic preference)
  std::vector<int> siblings;   // frames indistinguishable from `frame` in this demo
  std::vector<SE3> sibling_values;  // subject pose in each sibling frame (for L5 forks)
  SE3 value;                   // subject pose in `frame`
  double tol;                  // observed deviation floor (feeds fact tolerance)
  int segment;
};

struct L4Config {
  double speed_hi = 0.05;      // hysteresis band on EE speed (rad|m per s)
  double speed_lo = 0.01;
  int min_seg = 25;            // ticks; shorter segments merge forward
  double const_tol = 1e-3;     // max Log-deviation to call a relative pose constant
  double station_tol = 1e-3;   // max relative motion to call two frames co-stationary
};

namespace l4detail {

inline double pose_dev(const SE3& A, const SE3& B) {  // weighted Log distance
  Twist d = se3_log(se3_mul(se3_inv(A), B));
  return std::fmax(norm(d.w), norm(d.v));
}

// max deviation of rel pose F^-1 * S from its value at segment end
inline double max_dev_from_end(const DemoTrace& d, int subj, int frame, int t0, int t1) {
  SE3 end_rel = se3_mul(se3_inv(d.pose(frame, t1 - 1)), d.pose(subj, t1 - 1));
  double dev = 0;
  for (int t = t0; t < t1; ++t) {
    SE3 rel = se3_mul(se3_inv(d.pose(frame, t)), d.pose(subj, t));
    dev = std::fmax(dev, pose_dev(end_rel, rel));
  }
  return dev;
}

inline bool moved_in_world(const DemoTrace& d, int frame, int t0, int t1, double tol) {
  return max_dev_from_end(d, frame, FRAME_WORLD, t0, t1) > tol;
}

}  // namespace l4detail

inline std::vector<Segment> l4_segment(const DemoTrace& d, const L4Config& cfg = {}) {
  // contact-set changes are ALWAYS cuts (physically load-bearing, spec §4-L4.1);
  // speed-minimum cuts are secondary and yield to a contact cut within min_seg
  std::vector<int> anchors = {0, d.T()};
  for (int t = 1; t < d.T(); ++t)
    if (d.contacts[t] != d.contacts[t - 1]) anchors.push_back(t);
  std::sort(anchors.begin(), anchors.end());
  anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());

  std::vector<int> speed_cuts;
  bool armed = false;
  for (int t = 1; t < d.T(); ++t) {
    double sp = l4detail::pose_dev(d.ee[t - 1], d.ee[t]) / d.dt;
    if (sp > cfg.speed_hi) armed = true;
    if (armed && sp < cfg.speed_lo) { speed_cuts.push_back(t); armed = false; }
  }

  std::vector<int> kept = anchors;
  for (int c : speed_cuts) {
    bool clash = false;
    for (int a : kept) clash |= std::abs(c - a) < cfg.min_seg;
    if (!clash) kept.push_back(c);
  }
  std::sort(kept.begin(), kept.end());
  std::vector<Segment> segs;
  for (size_t i = 0; i + 1 < kept.size(); ++i) {
    int t0 = kept[i], t1 = kept[i + 1];
    // a contact MADE at the boundary is what terminated the segment (touch-down /
    // grasp) and is the terminal constraint; a broken contact is not terminal
    uint32_t standing = d.contacts[t1 - 1];
    uint32_t made = (t1 < d.T()) ? (d.contacts[t1] & ~standing) : 0u;
    segs.push_back({t0, t1, made ? made : standing, made});
  }
  return segs;
}

inline std::vector<Invariant> l4_extract(const DemoTrace& d,
                                         const std::vector<Segment>& segs,
                                         const L4Config& cfg = {}) {
  std::vector<Invariant> out;
  for (size_t si = 0; si < segs.size(); ++si) {
    const Segment& S = segs[si];
    std::vector<int> objs;
    for (int k = 0; k < d.n_obj(); ++k) objs.push_back(frame_obj(k));

    // --- constancy invariants: moving subject, constant in some frame ---
    std::vector<int> subjects = objs;
    subjects.push_back(FRAME_EE);
    for (int subj : subjects) {
      if (!l4detail::moved_in_world(d, subj, S.t0, S.t1, cfg.const_tol)) continue;
      for (int frame : subjects) {
        if (frame == subj) continue;
        double dev = l4detail::max_dev_from_end(d, subj, frame, S.t0, S.t1);
        if (dev < cfg.const_tol) {
          SE3 rel = se3_mul(se3_inv(d.pose(frame, S.t1 - 1)), d.pose(subj, S.t1 - 1));
          out.push_back({InvKind::ConstantRelPose, subj, frame, {}, {}, rel, dev,
                         static_cast<int>(si)});
        }
      }
    }

    // --- terminal invariant for the EE (and via grasp, whatever it carries) ---
    // preference: frames in contact with EE-side at segment end > object > world
    std::vector<int> pref;
    for (int b = 0; b < static_cast<int>(d.contact_frames.size()); ++b)
      if (S.contacts_at_end & (1u << b)) {
        auto [fa, fb] = d.contact_frames[b];
        int other = (fa == FRAME_EE || l4detail::max_dev_from_end(d, fa, FRAME_EE, S.t0,
                                                                 S.t1) < cfg.const_tol)
                        ? fb : fa;
        pref.push_back(other);
      }
    for (int o : objs) pref.push_back(o);
    pref.push_back(FRAME_WORLD);
    // drop the EE itself and dedupe, keep order
    std::vector<int> cand;
    for (int f : pref)
      if (f != FRAME_EE && std::find(cand.begin(), cand.end(), f) == cand.end())
        cand.push_back(f);
    int primary = cand.front();
    Invariant inv{InvKind::TerminalRelPose, FRAME_EE, primary, {}, {}, {}, cfg.const_tol,
                  static_cast<int>(si)};
    inv.value = se3_mul(se3_inv(d.pose(primary, S.t1 - 1)), d.pose(FRAME_EE, S.t1 - 1));
    // siblings: candidates stationary relative to primary during the segment —
    // a single demo cannot distinguish them from the primary (recorded, not hidden);
    // their demo-time values are kept so L5's fork resolution can retarget exactly
    for (size_t i = 1; i < cand.size(); ++i) {
      double rel_motion = l4detail::max_dev_from_end(d, cand[i], primary, S.t0, S.t1);
      if (rel_motion < cfg.station_tol) {
        inv.siblings.push_back(cand[i]);
        inv.sibling_values.push_back(
            se3_mul(se3_inv(d.pose(cand[i], S.t1 - 1)), d.pose(FRAME_EE, S.t1 - 1)));
      }
    }
    out.push_back(inv);
  }
  return out;
}

}  // namespace usk
