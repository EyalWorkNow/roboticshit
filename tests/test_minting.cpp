// Gates for PROGRAM MINTING (MASTER_PLAN_2 WP5, rupture R3):
//  N1 the machine AUTHORS: given a goal spec it was never taught (a stacked
//     tower ON the platform, in relocated scenes), the miner searches the
//     declared skill grammar, FALSIFIES the insufficient primitives on the
//     ledger, and adopts seq(deliver, stack) — verified on K=3 scene seeds
//     (a margin panel, not an anecdote).
//  N2 a second spec (obj0 delivered onto obj2) is satisfied by a RETARGETED
//     term the machine picks, not a taught one.
//  N3 minting is deterministic and audited: identical runs produce identical
//     ledger stream hashes, and provenance answers "who invented this".
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/minting.h"

using namespace usk;
const double dt = 0.002;

static TaughtTask teach_deliver(int seed) {
  ArmLab L(seed);
  TeachRecorder R;
  GhostHand H{{0.0, 0.7}, -1, &L, &R};
  Vec2 o0 = L.objs[0].p;
  H.hold(0.3);
  H.move_to({o0.x, o0.z + 0.02}, 1.6);
  H.hold(0.3); H.grip(0); H.hold(0.3);
  H.move_to({o0.x, 0.45}, 0.8);
  H.move_to({L.platform.x, 0.45}, 1.6);
  H.move_to({L.platform.x, L.platform.h + L.objs[0].size / 2 + 0.02}, 1.0);
  H.hold(0.3); H.release(); H.hold(0.3);
  H.move_to({0.0, 0.7}, 1.4);
  H.hold(0.3);
  return teach_compile(R);
}

static TaughtTask teach_stack(int seed) {
  ArmLab L(seed);
  TeachRecorder R;
  GhostHand H{{0.0, 0.7}, -1, &L, &R};
  Vec2 o1 = L.objs[1].p;
  H.hold(0.3);
  H.move_to({o1.x, o1.z + 0.02}, 1.6);
  H.hold(0.3); H.grip(1); H.hold(0.3);
  H.move_to({o1.x, 0.5}, 0.8);
  Vec2 o0 = L.objs[0].p;
  H.move_to({o0.x, 0.5}, 1.6);
  H.move_to({o0.x, o0.z + L.objs[0].size / 2 + L.objs[1].size / 2 + 0.02}, 1.0);
  H.hold(0.3); H.release(); H.hold(0.3);
  H.move_to({0.0, 0.7}, 1.4);
  H.hold(0.3);
  return teach_compile(R);
}

// the declared, bounded grammar pool
static std::vector<SkillTerm> make_pool() {
  std::vector<SkillTerm> P(6);
  P[0] = {SkillTerm::Prim, 0, -1, -1, -1, -1, -1, "deliver"};
  P[1] = {SkillTerm::Prim, 1, -1, -1, -1, -1, -1, "stack"};
  P[2].kind = SkillTerm::Seq; P[2].a = 0; P[2].b = 1;
  P[2].name = "seq(deliver,stack)";
  P[3].kind = SkillTerm::Seq; P[3].a = 1; P[3].b = 0;
  P[3].name = "seq(stack,deliver)";
  P[4].kind = SkillTerm::Retarget; P[4].child = 0; P[4].map_from = 6;
  P[4].map_to = 4; P[4].name = "retarget(deliver, platform->obj2)";
  P[5].kind = SkillTerm::Retarget; P[5].child = 1; P[5].map_from = 6;
  P[5].map_to = 4; P[5].name = "retarget(stack, platform->obj2)";
  return P;
}

static bool spec_tower(ArmLab& L) {
  double e0 = std::hypot(L.objs[0].p.x - L.platform.x,
                         L.objs[0].p.z - (L.platform.h + L.objs[0].size / 2));
  double e1 = std::hypot(L.objs[1].p.x - L.objs[0].p.x,
                         L.objs[1].p.z - (L.objs[0].p.z + L.objs[0].size / 2 +
                                          L.objs[1].size / 2));
  return e0 < 0.08 && e1 < 0.08;
}

static bool spec_on_obj2(ArmLab& L) {
  double e = std::hypot(L.objs[0].p.x - L.objs[2].p.x,
                        L.objs[0].p.z - (L.objs[2].p.z + L.objs[2].size / 2 +
                                         L.objs[0].size / 2));
  return e < 0.12;
}

int main() {
  TaughtTask DEL = teach_deliver(11), STK = teach_stack(22);
  assert(DEL.compiled.ok && STK.compiled.ok);
  std::vector<TaughtTask*> prims = {&DEL, &STK};
  auto pool = make_pool();
  std::vector<int> seeds = {77, 88, 99};

  auto run_all = [&](Epistemic& E) {
    MintResult A = mint(E, prims, pool, {0, 1, 2}, "tower_on_platform",
                        spec_tower, seeds, dt, 120);
    MintResult B = mint(E, prims, pool, {0, 4}, "obj0_on_obj2",
                        spec_on_obj2, seeds, dt, 120);
    return std::make_pair(A, B);
  };

  // ---------------- N1 + N2 ----------------
  Epistemic E;
  auto [A, B] = run_all(E);
  std::printf("N1 tower spec: adopted '%s' after %d candidates, %d falsified\n",
              A.adopted_term >= 0 ? pool[A.adopted_term].name.c_str() : "NONE",
              A.evaluated, A.falsified);
  assert(A.adopted_term == 2);           // seq(deliver,stack) — never taught
  assert(A.falsified >= 2);              // both bare primitives died honestly
  std::printf("N2 on-obj2 spec: adopted '%s' after %d candidates, %d falsified\n",
              B.adopted_term >= 0 ? pool[B.adopted_term].name.c_str() : "NONE",
              B.evaluated, B.falsified);
  assert(B.adopted_term == 4);           // the retargeted deliver
  assert(B.falsified >= 1);

  const EClaim* c = E.get(A.claim);
  assert(c && c->status == EClaim::LoadBearing && c->evidence_n >= 1);
  auto prov = E.provenance(A.claim);
  bool cites = false;
  for (const auto& line : prov)
    if (line.find("3/3 scene seeds") != std::string::npos) cites = true;
  assert(cites);
  std::printf("N1 provenance: %zu records; adoption cites the 3/3 seed panel\n",
              prov.size());

  // ---------------- N3: determinism of authorship ----------------
  Epistemic E2;
  run_all(E2);
  std::printf("N3 replay: hash %016llx vs %016llx\n",
              (unsigned long long)E.stream_hash(),
              (unsigned long long)E2.stream_hash());
  assert(E.stream_hash() == E2.stream_hash());

  std::puts("test_minting: OK");
  return 0;
}
