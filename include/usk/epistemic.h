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
#include <istream>
#include <ostream>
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
            Supersede, Transfer };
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
  uint64_t chain_prev() const { return chain_prev_; }

  // ---- THE CORPUS (MASTER_PLAN_2 WP3): knowledge that outlives the process.
  // The serialized form carries the claims' immutable birth data plus the
  // full append-only record stream; load() REPLAYS the stream through the
  // hash fold and refuses a corpus whose recomputed hash disagrees with the
  // stored one (tamper-evident). chain_prev links session k to the final
  // stream hash of session k-1 — a hash chain across the machine's lifetime.
  // fold the claims' immutable BIRTH data (topic/falsifier/scope are not in
  // any record, so the stream hash alone would leave them tamperable)
  uint64_t claims_hash() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
      h ^= v;
      h *= 1099511628211ull;
    };
    auto mixs = [&](const std::string& t) {
      for (char ch : t) mix(uint64_t(uint8_t(ch)));
      mix(0xFEu);                     // field separator
    };
    for (const auto& c : claims_) {
      mix(c.id);
      mixs(c.topic);
      mixs(c.proposition);
      mixs(c.falsifier);
      mixs(c.scope);
      mix(uint64_t(int64_t(c.lo * 1e6)));
      mix(uint64_t(int64_t(c.hi * 1e6)));
      mix(c.parent);
    }
    return h;
  }

  void save(std::ostream& os) const {
    os.precision(17);                 // doubles must round-trip exactly —
                                      // the hash folds int64(v*1e6)
    os << "USKCORPUS 2 " << hash_ << " " << claims_hash() << " "
       << chain_prev_ << " " << next_id_ << " " << claims_.size() << " "
       << records_.size() << "\n";
    for (const auto& c : claims_)
      os << "C|" << c.id << "|" << esc(c.topic) << "|" << esc(c.proposition)
         << "|" << esc(c.falsifier) << "|" << esc(c.scope) << "|" << c.lo
         << "|" << c.hi << "|" << c.parent << "\n";
    for (const auto& r : records_)
      os << "R|" << int(r.op) << "|" << r.claim_id << "|" << esc(r.note)
         << "|" << r.v0 << "|" << r.v1 << "|" << r.aux << "\n";
  }

  // load into an EMPTY ledger; returns false (and leaves it empty) on any
  // structural or hash mismatch. Statuses, evidence counts and the hash are
  // a fold over the replayed records, never trusted from the file.
  bool load(std::istream& is) {
    if (!claims_.empty() || !records_.empty()) return false;
    std::string tag;
    int ver = 0;
    uint64_t want_hash = 0, want_chash = 0, prev = 0, nid = 0;
    size_t nc = 0, nr = 0;
    if (!(is >> tag >> ver >> want_hash >> want_chash >> prev >> nid >> nc >>
          nr) ||
        tag != "USKCORPUS" || ver != 2)
      return false;
    std::string line;
    std::getline(is, line);
    std::vector<EClaim> claims;
    std::vector<ERecord> recs;
    for (size_t i = 0; i < nc + nr; ++i) {
      if (!std::getline(is, line)) return false;
      std::vector<std::string> f = split(line);
      if (f.size() == 9 && f[0] == "C") {
        EClaim c;
        c.id = std::stoull(f[1]);
        c.topic = unesc(f[2]);
        c.proposition = unesc(f[3]);
        c.falsifier = unesc(f[4]);
        c.scope = unesc(f[5]);
        c.lo = std::stod(f[6]);
        c.hi = std::stod(f[7]);
        c.parent = std::stoull(f[8]);
        claims.push_back(c);
      } else if (f.size() == 7 && f[0] == "R") {
        ERecord r;
        r.op = ERecord::Op(std::stoi(f[1]));
        r.claim_id = std::stoull(f[2]);
        r.note = unesc(f[3]);
        r.v0 = std::stod(f[4]);
        r.v1 = std::stod(f[5]);
        r.aux = std::stoull(f[6]);
        recs.push_back(r);
      } else {
        return false;
      }
    }
    claims_ = claims;
    for (auto& c : claims_) {
      c.status = EClaim::Probation;
      c.evidence_n = 0;
    }
    for (const auto& r : recs) replay(r);
    if (claims_hash() != want_chash) {
      claims_.clear();
      records_.clear();
      hash_ = 1469598103934665603ull;
      return false;
    }
    if (hash_ != want_hash) {
      claims_.clear();
      records_.clear();
      hash_ = 1469598103934665603ull;
      return false;
    }
    next_id_ = nid;
    chain_prev_ = prev;
    return true;
  }

  // start a NEW session ledger chained to a prior corpus' final hash
  void chain_from(const Epistemic& prev_session) {
    chain_prev_ = prev_session.stream_hash();
  }

  // ---- transfer morphism (MASTER_PLAN_2 WP4 semantics): a claim earned on
  // one body arrives on another as a PROBATIONARY PRIOR — same proposition,
  // same falsifier (re-armed), new scope, ZERO local evidence. A transferred
  // claim is a hypothesis again; compounding without dogma.
  uint64_t transfer_claim(const EClaim& src, const std::string& new_scope) {
    uint64_t id = assert_claim(src.topic, src.proposition, src.falsifier,
                               new_scope, src.lo, src.hi, 0);
    // the Transfer record documents lineage but is NOT local evidence —
    // graduation on the new body still requires observations made there
    push({ERecord::Transfer, id,
          "transferred prior from scope '" + src.scope + "' (evidence there: " +
              std::to_string(src.evidence_n) + "); probation re-armed",
          0, 0, src.id});
    return id;
  }

 private:
  static const char* op_name(ERecord::Op op) {
    static const char* names[] = {"assert", "evidence", "graduate", "falsify",
                                  "fork", "scope-restrict", "supersede",
                                  "transfer"};
    return names[op];
  }

  // ---- corpus helpers ----
  static std::string esc(const std::string& in) {
    std::string out;
    for (char ch : in) {
      if (ch == '\\') out += "\\\\";
      else if (ch == '|') out += "\\p";
      else if (ch == '\n') out += "\\n";
      else out += ch;
    }
    return out;
  }
  static std::string unesc(const std::string& in) {
    std::string out;
    for (size_t i = 0; i < in.size(); ++i) {
      if (in[i] == '\\' && i + 1 < in.size()) {
        char c = in[++i];
        out += (c == 'p' ? '|' : c == 'n' ? '\n' : c);
      } else {
        out += in[i];
      }
    }
    return out;
  }
  static std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> f;
    std::string cur;
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '\\' && i + 1 < line.size()) {
        cur += line[i];
        cur += line[++i];             // keep escapes intact for unesc
      } else if (line[i] == '|') {
        f.push_back(cur);
        cur.clear();
      } else {
        cur += line[i];
      }
    }
    f.push_back(cur);
    return f;
  }

  // replay one record: apply the SAME state effects the live op applied
  // (guards included), then push it through the hash fold
  void replay(const ERecord& r) {
    EClaim* c = find(r.claim_id);
    switch (r.op) {
      case ERecord::Assert:
      case ERecord::Fork:
      case ERecord::Transfer:
        break;                        // state lives in claim birth data
      case ERecord::Evidence:
        if (c && c->status != EClaim::Falsified) ++c->evidence_n;
        break;
      case ERecord::Graduate:
        if (c && c->status == EClaim::Probation && c->evidence_n >= 1)
          c->status = EClaim::LoadBearing;
        break;
      case ERecord::Falsify:
        if (c && c->status != EClaim::Falsified) c->status = EClaim::Falsified;
        break;
      case ERecord::ScopeRestrict:
        if (c) {
          c->status = EClaim::Superseded;
          EClaim* n = find(r.aux);
          if (n) {
            n->evidence_n = c->evidence_n;
            n->status = EClaim::LoadBearing;
          }
        }
        break;
      case ERecord::Supersede:
        if (c) c->status = EClaim::Superseded;
        break;
    }
    push(r);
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
  uint64_t chain_prev_ = 0;
};

}  // namespace usk
