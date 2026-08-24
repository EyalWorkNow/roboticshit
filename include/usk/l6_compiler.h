#pragma once
// L6 Task Compiler, host reference (USK_SPEC.md §4-L6).
// Compiles the ledger's active fact set into an executable program: one terminal
// clause per segment (reach subject to pose `value` in `frame`, tolerance eps),
// hold clauses (constancy facts monitored while the segment runs), the contact the
// segment must MAKE, and the gripper action derived from contact semantics:
// contact involving the EE => close; contact involving a held subject => open.
// Preconditions are explicit: a program referencing a frame the scene lacks is
// REFUSED with the missing frame named — never attempted (§10.5 surfaces here).
#include <cstdint>
#include <string>
#include <vector>

#include "usk/l5_ledger.h"

namespace usk {

enum class Grip { None, Close, Open };

struct SegProgram {
  uint64_t terminal_fact;
  std::vector<uint64_t> hold_facts;
  uint32_t contact_to_make;
  Grip grip;
  double eps;                  // robustness tolerance: rho = eps - dev
};

struct TaskProgram {
  std::vector<SegProgram> segs;
  int max_frame = 0;           // highest frame id referenced (precondition data)
};

struct CompileResult {
  bool ok;
  TaskProgram program;
  std::string refusal;         // names the missing piece when !ok
};

inline CompileResult l6_compile(const Ledger& L, int episode,
                                const std::vector<std::pair<int, int>>& contact_frames,
                                int n_scene_objects) {
  TaskProgram P;
  auto ids = L.active(episode);
  int max_seg = -1;
  for (uint64_t id : ids) max_seg = std::max(max_seg, L.get(id).segment);
  P.segs.resize(max_seg + 1);

  for (uint64_t id : ids) {
    const Fact& f = L.get(id);
    SegProgram& S = P.segs[f.segment];
    P.max_frame = std::max(P.max_frame, f.frame);
    if (f.kind == InvKind::TerminalRelPose) {
      S.terminal_fact = id;
      S.contact_to_make = f.contact_mask;
      S.eps = std::fmax(10.0 * f.tol, 5e-3);
      S.grip = Grip::None;
      for (int b = 0; b < static_cast<int>(contact_frames.size()); ++b)
        if (f.contact_mask & (1u << b)) {
          auto [fa, fb] = contact_frames[b];
          if (fa == FRAME_EE || fb == FRAME_EE) S.grip = Grip::Close;
        }
    } else {
      S.hold_facts.push_back(id);
    }
  }
  // Open derivation: a segment whose made-contact involves the subject of one of
  // its own hold facts (the held object touched something) releases after making it
  for (auto& S : P.segs)
    for (uint64_t h : S.hold_facts) {
      int held = L.get(h).subject;
      for (int b = 0; b < static_cast<int>(contact_frames.size()); ++b)
        if (S.contact_to_make & (1u << b)) {
          auto [fa, fb] = contact_frames[b];
          // a grip pair (involving the EE) is never a release trigger
          if (fa == FRAME_EE || fb == FRAME_EE) continue;
          if (fa == held || fb == held) S.grip = Grip::Open;
        }
    }
  // precondition: every referenced frame must exist in the scene
  for (auto& S : P.segs) {
    if (!S.terminal_fact)
      return {false, {}, "segment without terminal fact: demonstration incomplete"};
    int fr = L.get(S.terminal_fact).frame;
    if (fr >= 2 && fr - 2 >= n_scene_objects)
      return {false, {},
              "missing frame obj" + std::to_string(fr - 2) + ": required by fact " +
                  std::to_string(S.terminal_fact) + ", absent from scene"};
  }
  return {true, P, ""};
}

}  // namespace usk
