// Variable-physics demo + gate: the one-shot task from a single demonstration runs
// on a DYNAMIC plant while the physics changes mid-execution:
//   run A: payload attaches at grasp (+75% mass), gravity tilts 15 deg mid-carry,
//          actuator gain drops to 60% — the adaptive loop absorbs all three and the
//          task completes at the relocated target.
//   run B: actuator gain collapses to 5% (broken motor) — alpha leaves the declared
//          envelope, adaptation pins at the projection boundary, SAFE HALT with the
//          cause named. Robust means honest, not invincible (USK_SPEC.md §8, §10).
// With an output path argument, dumps both runs as a JS trace for the visual demo.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "demo_common.h"
#include "usk/l5_ledger.h"
#include "usk/l6_compiler.h"
#include "usk/l7_adaptive.h"

using namespace usk;

struct Event { int tick; const char* label; };

static DynamicWorld make_world() {
  DynamicWorld W;
  W.ee = SE3{eye(), {0.1, -0.1, 0.4}};
  W.obj = {SE3{so3_exp({0, 0, -0.8}), {-0.4, -0.3, 0.2}},
           SE3{so3_exp({0, 0, 1.1}), {0.6, -0.5, 0.05}}};
  W.pairs = {{FRAME_EE, frame_obj(0), 0.0, true},
             {frame_obj(0), frame_obj(1), 0.16, false}};
  W.obj_mass = {1.5, 0.0};  // obj0 weighs 1.5 kg: grasping it IS a physics change
  return W;
}

int main(int argc, char** argv) {
  demo::Scene sc;
  DemoTrace d = demo::make_demo(sc);
  auto segs = l4_segment(d);
  auto invs = l4_extract(d, segs);

  // ---------------- run A: three physics changes, task completes ----------------
  Ledger LA;
  l5_ingest(LA, invs, segs, 1);
  auto crA = l6_compile(LA, 1, d.contact_frames, 2);
  assert(crA.ok);
  DynamicWorld WA = make_world();
  std::vector<Event> evA;
  auto eventsA = [&](int t, DynamicWorld& W) {
    if (t == 500) {
      W.gravity = {9.81 * std::sin(0.26), 0, -9.81 * std::cos(0.26)};  // 15 deg tilt
      evA.push_back({t, "gravity tilted 15\\u00b0"});
    }
    if (t == 800) {
      W.gain = 0.6;
      evA.push_back({t, "actuator gain \\u2192 60%"});
    }
    if (t == 650) {
      W.wind = {2.0, -1.0, 0};  // constant disturbance: absorbed into g_hat
      evA.push_back({t, "wind 2.2 m/s\\u00b2 side-load"});
    }
  };
  int grasp_tick_A = -1;
  auto eventsA_wrap = [&](int t, DynamicWorld& W) {
    if (grasp_tick_A < 0 && W.grasped >= 0) {
      grasp_tick_A = t;
      evA.push_back({t, "grasp: +1.5 kg payload (+75% mass)"});
    }
    eventsA(t, W);
  };
  DynConfig cfgA;
  cfgA.vel_noise = 0.002;  // real sensors are noisy; the EMA-scaled gate must cope
  DynResult rA = l7_execute_dynamic(crA.program, WA, LA, eventsA_wrap, cfgA);
  std::printf("run A: status=%d ticks=%d (%.1f s sim)\n", int(rA.status), rA.ticks,
              rA.ticks * 0.005);
  assert(rA.status == ExecResult::Success);
  Twist perr = se3_log(se3_mul(se3_inv(se3_mul(WA.obj[1], sc.place_off)), WA.obj[0]));
  double place_err = std::fmax(norm(perr.w), norm(perr.v));
  double alpha_err = std::fabs(rA.trace.back().alpha_est - rA.trace.back().alpha_true) /
                     rA.trace.back().alpha_true;
  std::printf("run A: place err %.2e, final alpha est-vs-true rel err %.2f\n",
              place_err, alpha_err);
  assert(place_err < 3e-2);
  assert(alpha_err < 0.25);           // identification tracked the changed plant
  assert(grasp_tick_A > 0);

  // ---------------- run B: gain collapse => honest safe halt ----------------
  Ledger LB;
  l5_ingest(LB, invs, segs, 1);
  auto crB = l6_compile(LB, 1, d.contact_frames, 2);
  DynamicWorld WB = make_world();
  std::vector<Event> evB;
  auto eventsB = [&](int t, DynamicWorld& W) {
    if (t == 700) {
      W.gain = 0.05;
      evB.push_back({t, "actuator gain \\u2192 5% (failure)"});
    }
  };
  DynResult rB = l7_execute_dynamic(crB.program, WB, LB, eventsB);
  std::printf("run B: status=%d ticks=%d\nreason=%s\n", int(rB.status), rB.ticks,
              rB.reason.c_str());
  assert(rB.status == ExecResult::Halted);
  assert(rB.reason.find("projection boundary") != std::string::npos);
  assert(rB.reason.find("envelope") != std::string::npos);

  // ---------------- optional trace dump for the visual demo ----------------
  if (argc > 1) {
    FILE* f = fopen(argv[1], "w");
    assert(f);
    auto dump = [&](const char* name, const DynResult& r, const std::vector<Event>& ev,
                    const char* verdict) {
      fprintf(f, "\"%s\":{\"dt\":0.005,\"verdict\":\"%s\",\"reason\":\"%s\",\"rows\":[",
              name, verdict, r.status == ExecResult::Halted ? "halted: plant left the declared envelope" : "");
      for (size_t i = 0; i < r.trace.size(); ++i) {
        const auto& t = r.trace[i];
        fprintf(f, "%s[%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f]",
                i ? "," : "", t.tick, t.seg, t.grasped, t.ee[0], t.ee[1], t.ee[2],
                t.o0[0], t.o0[1], t.o0[2], t.o1[0], t.o1[1], t.o1[2], t.verr,
                t.alpha_est, t.alpha_true, t.gz_est, t.rho);
      }
      fprintf(f, "],\"events\":[");
      for (size_t i = 0; i < ev.size(); ++i)
        fprintf(f, "%s[%d,\"%s\"]", i ? "," : "", ev[i].tick, ev[i].label);
      fprintf(f, "]}");
    };
    fprintf(f, "window.TRACE={");
    dump("runA", rA, evA, "task completed under changing physics");
    fprintf(f, ",");
    dump("runB", rB, evB, "safe halt: outside declared envelope");
    fprintf(f, "};\n");
    fclose(f);
    std::printf("trace written to %s\n", argv[1]);
  }

  std::puts("test_adaptive_physics: OK");
  return 0;
}
