// Gates for THE CORPUS (MASTER_PLAN_2 WP3+WP4 semantics):
//  K1 round-trip: a ledger exercising EVERY op serializes, loads into a
//     fresh process-equivalent ledger with identical stream hash, statuses,
//     evidence counts and provenance; a single flipped byte is REFUSED.
//  K2 hash chain across sessions: session B is born chained to session A's
//     final hash; the chain is verifiable from the files alone.
//  K3 transfer morphism: a claim earned and load-bearing on body A arrives
//     on body B as PROBATION with zero local evidence (graduation by fiat
//     refused), provenance cites the source scope, and local evidence on B
//     graduates it — a transferred claim is a hypothesis again.
#include <cassert>
#include <cstdio>
#include <sstream>

#include "usk/epistemic.h"

using namespace usk;

static Epistemic build_session_a() {
  Epistemic E;
  uint64_t g = E.assert_claim("motor_gain_envelope",
                              "gains in [0.65,1.5] track within residual 0.3",
                              "tracking residual exceeds 0.55 for 2.5 s",
                              "body:ur5e", 0.65, 1.5);
  E.add_evidence(g, "8 s babble residual 0.11", 0.11);
  E.graduate(g);
  auto sib = E.fork("payload_source", "what added 1.5 kg?",
                    {"tool attached", "sensor drift"}, "weigh at probe posture");
  E.resolve_fork(sib, sib[0], "theta-delta weigh read 1.51 kg");
  uint64_t v = E.assert_claim("v_max", "cart speed 3.0 safe", "stop overruns",
                              "body:ur5e", 0, 3.0);
  E.add_evidence(v, "20 stops within bound", 20);
  E.graduate(v);
  E.scope_restrict(v, "loaded transit", 0, 1.8, "overrun at 2.4 loaded");
  uint64_t d = E.assert_claim("detector_bias", "camera honest within 12 mm",
                              "audited grasp disagrees > 12 mm", "body:ur5e");
  E.falsify(d, "audit earned +26 mm under injected lie", 0.026);
  return E;
}

int main() {
  // ---------------- K1: round-trip + tamper refusal ----------------
  Epistemic A = build_session_a();
  std::ostringstream out;
  A.save(out);
  std::string blob = out.str();

  Epistemic A2;
  std::istringstream in(blob);
  bool ok = A2.load(in);
  assert(ok);
  assert(A2.stream_hash() == A.stream_hash());
  assert(A2.n_records() == A.n_records());
  for (uint64_t id = 1; id < 12; ++id) {
    const EClaim *c = A.get(id), *c2 = A2.get(id);
    assert(!!c == !!c2);
    if (c) {
      assert(c->status == c2->status && c->evidence_n == c2->evidence_n);
      assert(c->proposition == c2->proposition && c->scope == c2->scope);
      assert(A.provenance(id) == A2.provenance(id));
    }
  }
  // tamper 1: flip one byte inside an evidence note (stream-hash coverage)
  std::string bad = blob;
  bad[bad.find("babble")] = 'X';
  Epistemic A3;
  std::istringstream in_bad(bad);
  assert(!A3.load(in_bad));
  assert(A3.n_records() == 0);
  // tamper 2: flip one byte inside a FALSIFIER (birth-data coverage — the
  // record stream never repeats it, the claims hash must catch it)
  std::string bad2 = blob;
  bad2[bad2.find("residual exceeds")] = 'X';
  Epistemic A4;
  std::istringstream in_bad2(bad2);
  assert(!A4.load(in_bad2));
  std::printf("K1 corpus round-trip: hash %016llx reproduced from file, "
              "provenance identical, tampered note AND tampered falsifier REFUSED\n",
              (unsigned long long)A2.stream_hash());

  // ---------------- K2: hash chain across sessions ----------------
  Epistemic B;
  B.chain_from(A2);
  uint64_t nb = B.assert_claim("braking_bound", "stop distance <= 0.74 v + 0.55",
                               "measured stop exceeds bound", "body:ur5e");
  B.add_evidence(nb, "100/100 stops within bound", 100);
  B.graduate(nb);
  std::ostringstream outB;
  B.save(outB);
  Epistemic B2;
  std::istringstream inB(outB.str());
  assert(B2.load(inB));
  assert(B2.chain_prev() == A.stream_hash());
  assert(B2.chain_prev() != 0);
  std::printf("K2 chain: session B carries prev=%016llx == session A final "
              "hash (verifiable from files alone)\n",
              (unsigned long long)B2.chain_prev());

  // ---------------- K3: transfer morphism ----------------
  const EClaim* src = A2.get(1);       // the graduated gain envelope on ur5e
  assert(src && src->status == EClaim::LoadBearing && src->evidence_n >= 1);
  Epistemic P;                          // the Panda's fresh corpus
  P.chain_from(A2);
  uint64_t t = P.transfer_claim(*src, "body:panda");
  const EClaim* tc = P.get(t);
  assert(tc->status == EClaim::Probation);
  assert(tc->evidence_n == 0);          // lineage note is NOT local evidence
  assert(!P.graduate(t));               // graduation by fiat refused
  bool cites = false;
  for (const auto& line : P.provenance(t))
    if (line.find("body:ur5e") != std::string::npos) cites = true;
  assert(cites);
  P.add_evidence(t, "panda babble residual 0.07 within envelope", 0.07);
  assert(P.graduate(t));
  std::printf("K3 transfer: ur5e claim arrived on panda as PROBATION "
              "(fiat graduation refused, source scope cited), local evidence "
              "graduated it\n");

  std::puts("test_corpus: OK");
  return 0;
}
