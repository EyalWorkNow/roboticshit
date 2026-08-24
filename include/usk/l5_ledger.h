#pragma once
// L5 Fact Ledger, host reference (USK_SPEC.md §4-L5).
// Append-only: facts are never mutated; revision = append a superseding fact.
// Deterministic resolution policy on contradiction:
//   step 1: if a recorded sibling frame explains the live observation, fork to it
//           (append superseding fact re-targeted to the sibling) and continue;
//   step 2: (parameter-change refork) needs L1 live confidence — lands with the rig;
//   step 3: escalate — safe halt with the violated fact named. Never extrapolate.
// The policy is a pure function of its inputs: same inputs => same outcome, always.
#include <cstdint>
#include <string>
#include <vector>

#include "usk/l4_invariants.h"
#include "usk/se3.h"

namespace usk {

struct Fact {
  uint64_t id = 0;
  InvKind kind;
  int subject, frame;
  std::vector<int> siblings;
  std::vector<SE3> sibling_values;
  SE3 value;
  double tol;
  int segment;
  uint32_t contact_mask;       // contact made at segment end (provenance from L4)
  uint64_t supersedes = 0;
  int episode;
};

enum class ResolutionKind { ForkToSibling, Escalate };

struct Resolution {
  ResolutionKind kind;
  uint64_t new_fact = 0;       // fork only
  int new_frame = -1;          // fork only
  std::string report;
};

class Ledger {
 public:
  uint64_t append(Fact f) {
    f.id = log_.size() + 1;
    if (f.supersedes) superseded_.push_back(f.supersedes);
    log_.push_back(std::move(f));
    return log_.back().id;
  }
  const Fact& get(uint64_t id) const { return log_[id - 1]; }
  bool is_superseded(uint64_t id) const {
    for (uint64_t s : superseded_) if (s == id) return true;
    return false;
  }
  std::vector<uint64_t> active(int episode) const {
    std::vector<uint64_t> out;
    for (const auto& f : log_)
      if (f.episode == episode && !is_superseded(f.id)) out.push_back(f.id);
    return out;
  }

  // Contradiction resolution. `satisfied_siblings`: indices into the violated
  // fact's sibling list whose demo-time value matches the LIVE observation
  // (evaluated by the executive; the ledger stays pure bookkeeping + policy).
  Resolution resolve(uint64_t violated, const std::vector<int>& satisfied_siblings) {
    const Fact& f = get(violated);
    if (!satisfied_siblings.empty()) {
      int si = satisfied_siblings.front();  // deterministic: first in recorded order
      Fact nf = f;
      nf.frame = f.siblings[si];
      nf.value = f.sibling_values[si];
      nf.siblings.clear();
      nf.sibling_values.clear();
      nf.supersedes = f.id;
      uint64_t nid = append(std::move(nf));
      return {ResolutionKind::ForkToSibling, nid, get(nid).frame,
              "single-demo frame ambiguity resolved: fact " + std::to_string(violated) +
                  " superseded by " + std::to_string(nid) + " in sibling frame " +
                  std::to_string(get(nid).frame)};
    }
    return {ResolutionKind::Escalate, 0, -1,
            "contradiction on fact " + std::to_string(violated) +
                " with no satisfiable sibling: safe halt (never extrapolate)"};
  }

  size_t size() const { return log_.size(); }

 private:
  std::vector<Fact> log_;             // append-only
  std::vector<uint64_t> superseded_;
};

// Ingest one episode's L4 output into the ledger. Returns appended fact ids.
inline std::vector<uint64_t> l5_ingest(Ledger& L, const std::vector<Invariant>& invs,
                                       const std::vector<Segment>& segs, int episode) {
  std::vector<uint64_t> ids;
  for (const auto& inv : invs) {
    Fact f{};
    f.kind = inv.kind;
    f.subject = inv.subject;
    f.frame = inv.frame;
    f.siblings = inv.siblings;
    f.sibling_values = inv.sibling_values;
    f.value = inv.value;
    f.tol = inv.tol;
    f.segment = inv.segment;
    // grip semantics downstream come from contacts MADE at the boundary: standing
    // contacts must not re-trigger grasp/release on every mid-carry segment
    f.contact_mask = segs[inv.segment].contacts_made;
    f.episode = episode;
    ids.push_back(L.append(std::move(f)));
  }
  return ids;
}

}  // namespace usk
