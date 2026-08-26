// epistemic.h — the ledger CALCULUS (MASTER_PLAN artifact 3, principle P-V).
//
// One substrate for everything the machine believes. A claim is a quadruple:
//     ⟨ proposition, evidence, falsifier, scope ⟩
// and the only operations are:
//     assert_claim   — a new belief enters ON PROBATION, with its falsifier
//                      named at birth (the falsifier precedes the claim)
//     add_evidence   — an observation supporting (or just informing) a claim
//     graduate       — probation -> load-bearing, only with evidence
//     falsify        — the named falsifier fired; the claim is dead forever,
//                      with the killing evidence attached
//     fork           — sibling hypotheses under one question; resolving
//                      evidence falsifies the losers and graduates the winner
//     scope_restrict — a claim survives by narrowing where it applies
//     supersede      — a refined claim replaces an old one, with lineage
//
// The record stream is APPEND-ONLY: nothing is ever edited or deleted;
// status is a fold over the stream. An FNV-1a hash over the stream makes any
// two runs comparable bit-for-bit (the replay discipline, applied to
// knowledge itself). provenance(id) answers "why do you believe this" as a
// chain of records — the audit surface no learned system offers.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace usk {

struct EClaim {
  enum Status { Probation, LoadBearing, Falsified, Superseded };
  uint64_t id = 0;
  std::string topic;         // e.g. "motor_gain_envelope"
  std::string proposition;   // human-auditable statement
  std::string falsifier;     // the named test that would kill this claim
  std::string scope;         // where the claim applies
  double lo = 0, hi = 0;     // numeric scope/interval payload (optional)
  Status status = Probation;
  uint64_t parent = 0;       // fork/supersede lineage (0 = root)
  int evidence_n = 0;
};

struct ERecord {
  enum Op { Assert, Evidence, Graduate, Falsify, Fork, ScopeRestrict,
            Supersede };
  Op op;
  uint64_t claim_id;
  std::string note;          // evidence text / new scope / killing evidence
  double v0 = 0, v1 = 0;     // numeric payload
  uint64_t aux = 0;          // e.g. superseding claim id
};

class Epistemic {
 public:
  // ---- operations (append-only) ----
  uint64_t assert_claim(const std::string& topic, const std::string& prop,
                        const std::string& falsifier, const std::string& scope,
                        double lo = 0, double hi = 0, uint64_t parent = 0) {
    EClaim c;
    c.id = next_id_++;
    c.topic = topic;
    c.proposition = prop;
    c.falsifier = falsifier;
    c.scope = scope;
    c.lo = lo;
    c.hi = hi;
    c.parent = parent;
    claims_.push_back(c);
    push({ERecord::Assert, c.id, prop, lo, hi, parent});
    return c.id;
  }

  void add_evidence(uint64_t id, const std::string& what, double v = 0) {
    EClaim* c = find(id);
    if (!c || c->status == EClaim::Falsified) return;
    ++c->evidence_n;
    push({ERecord::Evidence, id, what, v, 0, 0});
  }

  // graduation REQUIRES evidence: a belief cannot become load-bearing by fiat
  bool graduate(uint64_t id) {
    EClaim* c = find(id);
    if (!c || c->status != EClaim::Probation || c->evidence_n < 1) return false;
    c->status = EClaim::LoadBearing;
    push({ERecord::Graduate, id, "", 0, 0, 0});
    return true;
  }

  void falsify(uint64_t id, const std::string& killing_evidence, double v = 0) {
    EClaim* c = find(id);
    if (!c || c->status == EClaim::Falsified) return;
    c->status = EClaim::Falsified;
    push({ERecord::Falsify, id, killing_evidence, v, 0, 0});
  }

  // sibling hypotheses under one parent question
  std::vector<uint64_t> fork(const std::string& topic, const std::string& question,
                             const std::vector<std::string>& alternatives,
                             const std::string& falsifier) {
    uint64_t parent = assert_claim(topic, question, falsifier, "fork-root");
    std::vector<uint64_t> ids;
    for (const auto& alt : alternatives)
      ids.push_back(assert_claim(topic, alt, falsifier, "sibling", 0, 0, parent));
    push({ERecord::Fork, parent, question, double(alternatives.size()), 0, 0});
    return ids;
  }

  // resolve a fork: evidence kills the losers, the survivor graduates
  bool resolve_fork(const std::vector<uint64_t>& siblings, uint64_t winner,
                    const std::string& evidence) {
    bool found = false;
    for (uint64_t s : siblings)
      if (s == winner) found = true;
    if (!found) return false;
    for (uint64_t s : siblings) {
      if (s == winner) {
        add_evidence(s, evidence);
        graduate(s);
      } else {
        falsify(s, "sibling '" + std::to_string(winner) + "' won: " + evidence);
      }
    }
    return true;
  }

  // survival by narrowing: the old scope is superseded, not edited
  uint64_t scope_restrict(uint64_t id, const std::string& new_scope,
                          double lo, double hi, const std::string& why) {
    EClaim* c = find(id);
    if (!c || c->status == EClaim::Falsified) return 0;
    c->status = EClaim::Superseded;
    uint64_t nid = assert_claim(c->topic, c->proposition, c->falsifier,
                                new_scope, lo, hi, id);
    EClaim* n = find(nid);
    n->evidence_n = c->evidence_n;
    n->status = EClaim::LoadBearing;
    push({ERecord::ScopeRestrict, id, why, lo, hi, nid});
    return nid;
  }

  uint64_t supersede(uint64_t old_id, const std::string& new_prop,
                     const std::string& why) {
    EClaim* c = find(old_id);
    if (!c) return 0;
    c->status = EClaim::Superseded;
    uint64_t nid = assert_claim(c->topic, new_prop, c->falsifier, c->scope,
                                c->lo, c->hi, old_id);
    push({ERecord::Supersede, old_id, why, 0, 0, nid});
    return nid;
  }

  // ---- queries ----
  const EClaim* get(uint64_t id) const {
    for (const auto& c : claims_)
      if (c.id == id) return &c;
    return nullptr;
  }
  std::vector<const EClaim*> active(const std::string& topic) const {
    std::vector<const EClaim*> out;
    for (const auto& c : claims_)
      if (c.topic == topic &&
          (c.status == EClaim::Probation || c.status == EClaim::LoadBearing))
        out.push_back(&c);
    return out;
  }
  // "why do you believe this": the full lineage + every record touching it
  std::vector<std::string> provenance(uint64_t id) const {
    std::vector<std::string> out;
    uint64_t cur = id;
    while (cur != 0) {
      const EClaim* c = get(cur);
      if (!c) break;
      for (const auto& r : records_)
        if (r.claim_id == cur)
          out.push_back("claim " + std::to_string(cur) + " [" +
                        op_name(r.op) + "] " + r.note);
      cur = c->parent;
    }
    return out;
  }
  size_t n_records() const { return records_.size(); }
  uint64_t stream_hash() const { return hash_; }

 private:
  static const char* op_name(ERecord::Op op) {
    static const char* names[] = {"assert", "evidence", "graduate", "falsify",
                                  "fork", "scope-restrict", "supersede"};
    return names[op];
  }
  EClaim* find(uint64_t id) {
    for (auto& c : claims_)
      if (c.id == id) return &c;
    return nullptr;
  }
  void push(const ERecord& r) {
    records_.push_back(r);
    // FNV-1a over the semantic content — replayable knowledge
    auto mix = [&](uint64_t v) {
      hash_ ^= v;
      hash_ *= 1099511628211ull;
    };
    mix(uint64_t(r.op));
    mix(r.claim_id);
    for (char ch : r.note) mix(uint64_t(uint8_t(ch)));
    mix(uint64_t(int64_t(r.v0 * 1e6)));
    mix(uint64_t(int64_t(r.v1 * 1e6)));
    mix(r.aux);
  }

  std::vector<EClaim> claims_;
  std::vector<ERecord> records_;
  uint64_t next_id_ = 1;
  uint64_t hash_ = 1469598103934665603ull;
};

}  // namespace usk
