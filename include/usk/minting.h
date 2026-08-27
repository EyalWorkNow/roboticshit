// minting.h — PROGRAM MINTING (MASTER_PLAN_2 WP5, rupture R3).
//
// The self-curriculum graduates from tuning knob values to AUTHORING skills:
// the amendment space is the skill grammar itself,
//
//     S ::= prim_i | seq(S, S) | retarget(S, frame_map)
//
// enumerated as a bounded, declared candidate list (the house discipline:
// auditable search spaces, not open-ended generation). A candidate is
// executed against a DECLARED GOAL SPEC the machine was never taught, on K
// deterministic scene seeds (a small margin panel, not one anecdote). Every
// candidate is a ledger claim with its falsifier named at birth; failures
// are FALSIFIED forever, the satisfier graduates and becomes a minted skill
// whose provenance answers "who invented this and on what evidence".
#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "usk/epistemic.h"
#include "usk/skill_algebra.h"

namespace usk {

struct SkillTerm {
  enum Kind { Prim, Seq, Retarget } kind = Prim;
  int prim = 0;                    // index into the taught primitives
  int a = -1, b = -1;              // child term indices (Seq)
  int child = -1;                  // child term index (Retarget)
  int map_from = -1, map_to = -1;  // frame substitution (Retarget)
  std::string name;
};

// flatten a term into sequential legs of (primitive index, frame map);
// retarget composes into the map of every leg beneath it
inline void term_legs(const std::vector<SkillTerm>& pool, int t,
                      std::vector<std::pair<int, std::array<int, 16>>>& out,
                      std::array<int, 16> fmap) {
  const SkillTerm& s = pool[t];
  switch (s.kind) {
    case SkillTerm::Prim:
      out.push_back({s.prim, fmap});
      break;
    case SkillTerm::Seq:
      term_legs(pool, s.a, out, fmap);
      term_legs(pool, s.b, out, fmap);
      break;
    case SkillTerm::Retarget: {
      std::array<int, 16> m = fmap;
      m[s.map_from] = fmap[s.map_to];
      term_legs(pool, s.child, out, m);
      break;
    }
  }
}

// execute a term on one lab: run each leg's compiled program to completion
inline bool term_execute(ArmLab& L, const std::vector<TaughtTask*>& prims,
                         const std::vector<SkillTerm>& pool, int t,
                         double dt, double budget_s) {
  std::array<int, 16> id{};
  for (int i = 0; i < 16; ++i) id[i] = i;
  std::vector<std::pair<int, std::array<int, 16>>> legs;
  term_legs(pool, t, legs, id);
  int n = static_cast<int>(budget_s / dt);
  int i = 0;
  for (auto& [p, m] : legs) {
    TaughtTask* T = prims[p];
    L.load_program(const_cast<Ledger*>(&T->ledger), &T->compiled.program,
                   T->pairs, m.data());
    int leg_end = i + n;
    for (; i < leg_end && !L.prog_done && !L.halted; ++i) L.step(dt);
    if (!L.prog_done || L.halted) return false;
  }
  return true;
}

// the minting loop: evaluate every declared candidate against the spec on K
// scene seeds; ledger-audited adoption
struct MintResult {
  int adopted_term = -1;
  uint64_t claim = 0;
  int falsified = 0, evaluated = 0;
};

inline MintResult mint(Epistemic& led, const std::vector<TaughtTask*>& prims,
                       const std::vector<SkillTerm>& pool,
                       const std::vector<int>& candidates,
                       const std::string& spec_name,
                       const std::function<bool(ArmLab&)>& spec,
                       const std::vector<int>& scene_seeds, double dt,
                       double budget_s) {
  MintResult R;
  for (int t : candidates) {
    ++R.evaluated;
    uint64_t claim = led.assert_claim(
        "minted/" + spec_name, "term " + pool[t].name + " satisfies " + spec_name,
        "spec unmet on any of the declared scene seeds",
        "relocated scenes, seeds declared at mint time");
    int hit = 0;
    for (int seed : scene_seeds) {
      ArmLab L(seed);
      while (L.mode == ArmLab::CAL) L.step(dt);
      bool done = term_execute(L, prims, pool, t, dt, budget_s);
      if (done && spec(L)) ++hit;
    }
    if (hit == static_cast<int>(scene_seeds.size())) {
      led.add_evidence(claim, "spec satisfied on " + std::to_string(hit) + "/" +
                                  std::to_string(scene_seeds.size()) +
                                  " scene seeds", hit);
      led.graduate(claim);
      R.adopted_term = t;
      R.claim = claim;
      return R;
    }
    led.falsify(claim, "spec met on only " + std::to_string(hit) + "/" +
                           std::to_string(scene_seeds.size()) + " seeds", hit);
    ++R.falsified;
  }
  return R;
}

}  // namespace usk
