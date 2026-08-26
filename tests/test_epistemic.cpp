// Gates for the epistemic ledger calculus (MASTER_PLAN artifact 3):
//  E1 lifecycle: probation -> evidence -> graduate; the named falsifier fires
//     -> falsified forever; scope-restrict survives by narrowing; provenance
//     answers "why do you believe this"; graduation WITHOUT evidence refused.
//  E2 forks: sibling hypotheses; resolving evidence graduates the winner and
//     falsifies the losers, with the lineage intact.
//  E3 replay: identical operation streams give identical hashes; a one-bit
//     difference in evidence changes the hash.
//  E4 first real consumer: the arm's identified-gain envelope becomes a
//     LIVING CLAIM — asserted at first calibration with its falsifier named,
//     evidence added per calibration, and on a real actuator collapse (the
//     L4 scenario) the claim is FALSIFIED with the measured ratio attached,
//     while the halt reason cites the claim.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm3d_lab.h"
#include "usk/epistemic.h"

using namespace usk;

int main() {
  // ---------------- E1: lifecycle ----------------
  {
    Epistemic E;
    uint64_t c = E.assert_claim(
        "ground_friction", "mu >= 0.5 on the traversed region",
        "slip event with mu_t below scope", "region x in [0,4]", 0.5, 1.2);
    assert(!E.graduate(c));                      // no evidence -> refused
    E.add_evidence(c, "40 clean stances, demand ratio up to 0.41", 0.41);
    assert(E.graduate(c));
    assert(E.get(c)->status == EClaim::LoadBearing);
    // survival by narrowing
    uint64_t c2 = E.scope_restrict(c, "region x in [0,2.2]", 0.5, 1.2,
                                   "ice found past 2.2");
    assert(E.get(c)->status == EClaim::Superseded);
    assert(E.get(c2)->status == EClaim::LoadBearing);
    // the named falsifier fires
    E.falsify(c2, "slip at x=1.7 with mu_t=0.12", 0.12);
    assert(E.get(c2)->status == EClaim::Falsified);
    E.add_evidence(c2, "late evidence must not resurrect", 0);
    assert(E.get(c2)->status == EClaim::Falsified);
    auto why = E.provenance(c2);
    assert(why.size() >= 3);                     // restrict + falsify + lineage
    std::printf("E1 lifecycle: %zu records, provenance depth %zu\n",
                E.n_records(), why.size());
  }

  // ---------------- E2: forks ----------------
  {
    Epistemic E;
    auto sibs = E.fork("carry_frame", "which frame does the carry terminal bind?",
                       {"platform frame", "object-0 frame", "world frame"},
                       "relocated-scene execution diverges");
    assert(sibs.size() == 3);
    assert(E.resolve_fork(sibs, sibs[0],
                          "platform moved; execution followed it (err 9mm)"));
    assert(E.get(sibs[0])->status == EClaim::LoadBearing);
    assert(E.get(sibs[1])->status == EClaim::Falsified);
    assert(E.get(sibs[2])->status == EClaim::Falsified);
    std::printf("E2 forks: winner graduated, %d losers falsified\n", 2);
  }

  // ---------------- E3: replay determinism ----------------
  {
    auto run = [](const char* ev) {
      Epistemic E;
      uint64_t c = E.assert_claim("t", "p", "f", "s", 0, 1);
      E.add_evidence(c, ev, 1.0);
      E.graduate(c);
      return E.stream_hash();
    };
    assert(run("evidence-A") == run("evidence-A"));
    assert(run("evidence-A") != run("evidence-B"));
    std::printf("E3 replay: identical streams hash identically; "
                "one changed byte diverges\n");
  }

  // ---------------- E4: the gain envelope as a living claim ----------------
  {
    Epistemic E;
    Lab3D L(44);
    // run to first CAL completion, then assert the claim the way the
    // executive would: falsifier named at birth
    for (int i = 0; i < 12500; ++i) L.step(0.002);
    uint64_t claim = E.assert_claim(
        "motor_gain_envelope",
        "relative motor gain within [0.15, 1.8] of first calibration",
        "inertial-column norm ratio at CAL completion leaves [0.15, 1.8]",
        "this plant, since first calibration", 0.15, 1.8);
    E.add_evidence(claim, "first calibration completed; sweep valid", 1.0);
    assert(E.graduate(claim));
    // silent collapse (the L4 scenario)
    for (int j = 0; j < 3; ++j) L.A.pl.gain[j] = 0.03;
    for (int i = 0; i < 30000 && !L.halted; ++i) L.step(0.002);
    assert(L.halted);
    // the halt evidence falsifies the claim, with the measured ratio attached
    E.falsify(claim, "halt: " + L.halt_reason, 0.03);
    assert(E.get(claim)->status == EClaim::Falsified);
    auto why = E.provenance(claim);
    bool cites = false;
    for (const auto& s : why)
      if (s.find("outside the declared gain envelope") != std::string::npos)
        cites = true;
    assert(cites);
    std::printf("E4 living claim: envelope claim falsified by the halt; "
                "provenance cites the named reason\n");
  }

  std::puts("test_epistemic: OK");
  return 0;
}
