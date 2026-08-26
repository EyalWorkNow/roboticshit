// Gates for self-experimentation (MASTER_PLAN phase C):
//  X1 the recovery claim: the grasp stack is deliberately DE-TUNED (reckless
//     carry speed, careful-carry disabled, impatient weighing). With no
//     operator input, the curriculum runs bounded, deterministic experiments
//     and must recover >= 80% of the hand-tuned reference score.
//  X2 the audit claim: every adopted amendment is a load-bearing ledger
//     claim carrying its episode scores as evidence; at least one candidate
//     was FALSIFIED (the search really rejected things); provenance answers
//     "why is this knob set this way".
//  X3 determinism: identical curriculum runs produce identical ledgers
//     (stream hash) — self-experimentation under the replay discipline.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/arm3d_lab.h"
#include "usk/curriculum.h"

using namespace usk;
const double dt = 0.002;

// one DETERMINISTIC episode: fixed seed, fixed duration, score =
// deliveries - 0.5 * slips  (the machine's own scoreboard)
static double episode(const std::vector<double>& v) {
  Lab3D L(4242);
  L.fingers = 4;
  L.grip_force = 40.0 * v[0];        // squeeze effort
  L.tune_vcap = v[1];
  L.tune_weigh = v[2];
  for (int i = 0; i < int(45.0 / dt); ++i) L.step(dt);
  return L.deliveries - 0.5 * L.slips;
}

int main() {
  // hand-tuned reference (all knobs 1.0)
  double ref = episode({1.0, 1.0, 1.0});
  // the de-tuned start the machine wakes up with
  double detuned = episode({0.3, 2.2, 0.15});
  std::printf("reference score %.1f | de-tuned start %.1f\n", ref, detuned);
  assert(detuned < 0.65 * ref);      // the sabotage is real

  auto build = [&](Epistemic& E) {
    std::vector<Knob> knobs = {
        {"squeeze_effort", {0.3, 0.6, 1.0}, 0},
        {"carry_speed", {2.2, 1.5, 1.0}, 0},
        {"weigh_patience", {0.15, 1.0}, 0},
    };
    return Curriculum(&E, knobs, episode);
  };

  // ---------------- X1 + X2 ----------------
  Epistemic E;
  auto C = build(E);
  double final_score = C.run(24);
  std::printf("X1 recovery: %.1f -> %.1f (ref %.1f) in %d self-experiments, "
              "%d amendments adopted\n",
              detuned, final_score, ref, C.episodes(), C.adopted());
  assert(final_score >= 0.8 * ref);
  assert(C.adopted() >= 1);

  int load_bearing = 0, falsified = 0, with_evidence = 0;
  for (const char* topic : {"amendment/squeeze_effort", "amendment/carry_speed",
                            "amendment/weigh_patience"}) {
    for (const EClaim* c : E.active(topic)) {
      if (c->status == EClaim::LoadBearing) {
        ++load_bearing;
        if (c->evidence_n >= 1) ++with_evidence;
      }
    }
  }
  // count falsified candidates by scanning ids
  for (uint64_t id = 1; id < 200; ++id) {
    const EClaim* c = E.get(id);
    if (c && c->topic.rfind("amendment/", 0) == 0 &&
        c->status == EClaim::Falsified)
      ++falsified;
  }
  std::printf("X2 audit: %d load-bearing amendments (all %d with evidence), "
              "%d candidates falsified\n",
              load_bearing, with_evidence, falsified);
  assert(load_bearing == C.adopted());
  assert(with_evidence == load_bearing);
  assert(falsified >= 1);

  // ---------------- X3: determinism of self-experimentation ----------------
  Epistemic E2;
  auto C2 = build(E2);
  double final2 = C2.run(24);
  std::printf("X3 replay: run A hash %016llx, run B hash %016llx, scores %.1f/%.1f\n",
              (unsigned long long)E.stream_hash(),
              (unsigned long long)E2.stream_hash(), final_score, final2);
  assert(E.stream_hash() == E2.stream_hash());
  assert(final_score == final2);

  std::puts("test_curriculum: OK");
  return 0;
}
