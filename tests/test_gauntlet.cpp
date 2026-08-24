// Wk 9-11 gates (USK_SPEC.md §11, §9.4-9.5 slices on sim):
//  (a) mid-execution target relocation: task completes at the NEW location, no restart
//  (b) grasp slip injection: contradiction fires, deterministic ESCALATE, safe halt
//      with the violated fact named — never silent degradation
//  (c) ledger resolution policy unit: sibling fork (append-only supersession chain,
//      deterministic ids) and escalate; a superseded fact stays readable (audit).
#include <cassert>
#include <cmath>
#include <cstdio>

#include "demo_common.h"
#include "usk/l5_ledger.h"
#include "usk/l6_compiler.h"
#include "usk/l7_exec.h"

using namespace usk;

// Event injection strategy: the executive re-reads frame poses from the world every
// tick, so perturbations are injected by splitting the program into prefix/suffix
// and mutating the world between the runs — same code path, no special hooks.
int main() {
  demo::Scene sc;
  DemoTrace d = demo::make_demo(sc);
  auto segs = l4_segment(d);
  auto invs = l4_extract(d, segs);

  // ---------- (c) ledger policy unit ----------
  {
    Ledger L;
    auto ids = l5_ingest(L, invs, segs, 1);
    // reach terminal fact has siblings (obj1, world) recorded by L4
    uint64_t reach_fact = 0;
    for (uint64_t id : ids) {
      const Fact& f = L.get(id);
      if (f.kind == InvKind::TerminalRelPose && f.segment == 0) reach_fact = id;
    }
    assert(reach_fact && L.get(reach_fact).siblings.size() == 2);
    size_t before = L.size();
    Resolution res = L.resolve(reach_fact, {0});  // first sibling satisfied
    assert(res.kind == ResolutionKind::ForkToSibling);
    assert(L.size() == before + 1);                       // append-only: one new fact
    assert(L.is_superseded(reach_fact));                  // old out of the active set
    const Fact& nf = L.get(res.new_fact);
    assert(nf.supersedes == reach_fact);                  // chain preserved
    assert(nf.frame == L.get(reach_fact).siblings[0]);    // retargeted to the sibling
    assert(L.get(reach_fact).frame != nf.frame);          // old fact still readable
    // determinism: same inputs on a fresh ledger => same ids, same outcome
    Ledger L2;
    l5_ingest(L2, invs, segs, 1);
    Resolution res2 = L2.resolve(reach_fact, {0});
    assert(res2.new_fact == res.new_fact && res2.report == res.report);
    // no satisfiable sibling => escalate, nothing appended
    size_t sz = L.size();
    Resolution esc = L.resolve(res.new_fact, {});
    assert(esc.kind == ResolutionKind::Escalate && L.size() == sz);
    assert(esc.report.find(std::to_string(res.new_fact)) != std::string::npos);
  }

  // ---------- (a) mid-execution target relocation ----------
  {
    Ledger L;
    l5_ingest(L, invs, segs, 1);
    auto cr = l6_compile(L, 1, d.contact_frames, 2);
    assert(cr.ok);
    KinematicWorld W;
    W.ee = SE3{eye(), {0.1, -0.1, 0.4}};
    W.obj = {SE3{so3_exp({0, 0, -0.8}), {-0.4, -0.3, 0.2}},
             SE3{so3_exp({0, 0, 1.1}), {0.6, -0.5, 0.05}}};
    W.pairs = {{FRAME_EE, frame_obj(0), 0.0, true},
               {frame_obj(0), frame_obj(1), 0.16, false}};
    // relocate obj1 mid-run: split execution — run seg 0 to completion by executing
    // a 1-segment prefix program, mutate the world, then run the remainder. The
    // executive re-reads frame poses every tick, so the suffix targets the NEW pose.
    TaskProgram prefix = cr.program, suffix = cr.program;
    prefix.segs.resize(1);
    suffix.segs.erase(suffix.segs.begin());
    ExecResult r0 = l7_execute(prefix, W, L);
    assert(r0.status == ExecResult::Success && W.grasped == 0);
    SE3 obj1_new{so3_exp({0, 0, -0.4}), {-0.2, 0.55, 0.3}};   // the perturbation
    W.obj[1] = obj1_new;
    ExecResult r1 = l7_execute(suffix, W, L);
    assert(r1.status == ExecResult::Success);
    Twist err = se3_log(se3_mul(se3_inv(se3_mul(obj1_new, sc.place_off)), W.obj[0]));
    double pe = std::fmax(norm(err.w), norm(err.v));
    std::printf("relocation: placed at moved target, err %.2e\n", pe);
    assert(pe < 2e-2);
  }

  // ---------- (b) slip injection => contradiction => named safe halt ----------
  {
    Ledger L;
    l5_ingest(L, invs, segs, 1);
    auto cr = l6_compile(L, 1, d.contact_frames, 2);
    KinematicWorld W;
    W.ee = SE3{eye(), {0.1, -0.1, 0.4}};
    W.obj = {SE3{so3_exp({0, 0, -0.8}), {-0.4, -0.3, 0.2}},
             SE3{so3_exp({0, 0, 1.1}), {0.6, -0.5, 0.05}}};
    W.pairs = {{FRAME_EE, frame_obj(0), 0.0, true},
               {frame_obj(0), frame_obj(1), 0.16, false}};
    TaskProgram prefix = cr.program, suffix = cr.program;
    prefix.segs.resize(1);
    suffix.segs.erase(suffix.segs.begin());
    assert(l7_execute(prefix, W, L).status == ExecResult::Success);
    // let the carry start, then the object slips out of the gripper
    ExecConfig cfg;
    // run a few ticks of carry manually? no — inject BEFORE the suffix: detach now;
    // the carry's hold fact (grasped object constant rel EE) is violated immediately
    W.force_detach();
    ExecResult r = l7_execute(suffix, W, L, cfg);
    assert(r.status == ExecResult::Halted);
    const Fact& vf = L.get(r.violated_fact);
    assert(vf.kind == InvKind::ConstantRelPose);          // the grasp fact, by name
    std::printf("slip: halted on fact %llu (%s)\n",
                (unsigned long long)r.violated_fact, r.reason.c_str());
    assert(r.reason.find("safe halt") != std::string::npos);
  }

  std::puts("test_gauntlet: OK");
  return 0;
}
