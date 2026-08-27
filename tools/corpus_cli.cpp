// corpus_cli — drive THE CORPUS from the command line (MASTER_PLAN_2 WP4).
// Lets mission scripts (python) manage claims in the real hash-chained C++
// corpus files instead of a parallel bookkeeping world.
//
//   corpus_cli new    <file>
//   corpus_cli assert <file> <topic> <prop> <falsifier> <scope> [lo hi]
//   corpus_cli evidence <file> <id> <note> [v]
//   corpus_cli graduate <file> <id>
//   corpus_cli falsify  <file> <id> <killing-evidence>
//   corpus_cli transfer <src> <id> <dst> <new_scope>   (dst created, chained)
//   corpus_cli show   <file> [id]
//
// Mutating commands load, verify the hash chain, apply one op, save.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "usk/epistemic.h"

using namespace usk;

static bool load_file(Epistemic& E, const char* path) {
  std::ifstream f(path);
  if (!f) return false;
  return E.load(f);
}

static bool save_file(const Epistemic& E, const char* path) {
  std::ofstream f(path);
  if (!f) return false;
  E.save(f);
  return true;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: corpus_cli <cmd> <file> ...\n");
    return 2;
  }
  const char* cmd = argv[1];
  const char* path = argv[2];

  if (!std::strcmp(cmd, "new")) {
    Epistemic E;
    if (!save_file(E, path)) return 1;
    std::printf("ok %016llx\n", (unsigned long long)E.stream_hash());
    return 0;
  }

  Epistemic E;
  if (!load_file(E, path)) {
    std::fprintf(stderr, "corpus load FAILED (missing or tampered): %s\n", path);
    return 1;
  }

  if (!std::strcmp(cmd, "assert") && argc >= 7) {
    double lo = argc > 7 ? std::atof(argv[7]) : 0;
    double hi = argc > 8 ? std::atof(argv[8]) : 0;
    uint64_t id = E.assert_claim(argv[3], argv[4], argv[5], argv[6], lo, hi);
    if (!save_file(E, path)) return 1;
    std::printf("%llu\n", (unsigned long long)id);
    return 0;
  }
  if (!std::strcmp(cmd, "evidence") && argc >= 5) {
    E.add_evidence(std::strtoull(argv[3], nullptr, 10), argv[4],
                   argc > 5 ? std::atof(argv[5]) : 0);
    if (!save_file(E, path)) return 1;
    std::puts("ok");
    return 0;
  }
  if (!std::strcmp(cmd, "graduate") && argc >= 4) {
    bool ok = E.graduate(std::strtoull(argv[3], nullptr, 10));
    if (!save_file(E, path)) return 1;
    std::puts(ok ? "ok" : "REFUSED (no local evidence or not on probation)");
    return ok ? 0 : 3;
  }
  if (!std::strcmp(cmd, "falsify") && argc >= 5) {
    E.falsify(std::strtoull(argv[3], nullptr, 10), argv[4]);
    if (!save_file(E, path)) return 1;
    std::puts("ok");
    return 0;
  }
  if (!std::strcmp(cmd, "transfer") && argc >= 6) {
    const EClaim* src = E.get(std::strtoull(argv[3], nullptr, 10));
    if (!src) {
      std::fprintf(stderr, "no such claim\n");
      return 1;
    }
    Epistemic D;
    std::ifstream f(argv[4]);
    if (f.good()) {
      if (!D.load(f)) {
        std::fprintf(stderr, "dst corpus tampered\n");
        return 1;
      }
    } else {
      D.chain_from(E);              // fresh dst session chained to the source
    }
    uint64_t id = D.transfer_claim(*src, argv[5]);
    if (!save_file(D, argv[4])) return 1;
    std::printf("%llu\n", (unsigned long long)id);
    return 0;
  }
  if (!std::strcmp(cmd, "show")) {
    if (argc > 3) {
      for (const auto& line :
           E.provenance(std::strtoull(argv[3], nullptr, 10)))
        std::printf("%s\n", line.c_str());
    } else {
      std::printf("records=%zu hash=%016llx chain_prev=%016llx\n",
                  E.n_records(), (unsigned long long)E.stream_hash(),
                  (unsigned long long)E.chain_prev());
    }
    return 0;
  }
  std::fprintf(stderr, "bad command/arity\n");
  return 2;
}
