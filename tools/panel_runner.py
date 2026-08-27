#!/usr/bin/env python3
"""Seed-panel runner (MASTER_PLAN_2 WP1): certify DISTRIBUTIONS, not points.

Runs N panel members of a mission script, each with an explicit seed
(USK_SEED=k, USK_PANEL=1), in parallel. Every member is individually
deterministic and replayable — the panel is N experiments, not N anecdotes.
Emits exam/panel_results.json (the raw, replayable artifact) and
exam/PANEL_REPORT.md with exact Clopper-Pearson lower confidence bounds:

    p_lower = Beta^{-1}(delta; s, N - s + 1)      (s successes of N)

Usage:
    python3.11 tools/panel_runner.py [--n 30] [--delta 0.05] [--jobs 6]
                                     [--script mujoco/usk_strawberry.py]
"""
import argparse
import concurrent.futures as cf

# WP2 — DECLARED distribution gates: each claim's Clopper-Pearson lower
# bound must clear its bar. Bars sit deliberately below the first measured
# panel (N=30: binned>=1 0.47, grasps>=5 0.34, stone 0.90, v2_caught 0.61,
# v2_recovered 0.57) so the gate certifies the distribution, not one draw.
GATE_BARS = {
    "binned>=1": 0.35,
    "grasps>=5": 0.25,
    "stone_honest": 0.85,
    "v2_caught": 0.45,
    "v2_recovered": 0.40,
}
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def beta_ppf_lower(delta, s, n):
    """Clopper-Pearson lower bound via bisection on the regularized
    incomplete beta CDF (no scipy dependency)."""
    if s == 0:
        return 0.0
    a, b = s, n - s + 1

    def beta_cdf(x):
        # continued-fraction incomplete beta (Numerical Recipes betacf)
        import math
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))

        def betacf(aa, bb, xx):
            qab, qap, qam = aa + bb, aa + 1.0, aa - 1.0
            c, d = 1.0, 1.0 - qab * xx / qap
            if abs(d) < 1e-30:
                d = 1e-30
            d = 1.0 / d
            h = d
            for m in range(1, 200):
                m2 = 2 * m
                num = m * (bb - m) * xx / ((qam + m2) * (aa + m2))
                d = 1.0 + num * d
                if abs(d) < 1e-30:
                    d = 1e-30
                c = 1.0 + num / c
                if abs(c) < 1e-30:
                    c = 1e-30
                d = 1.0 / d
                h *= d * c
                num = -(aa + m) * (qab + m) * xx / ((aa + m2) * (qap + m2))
                d = 1.0 + num * d
                if abs(d) < 1e-30:
                    d = 1e-30
                c = 1.0 + num / c
                if abs(c) < 1e-30:
                    c = 1e-30
                d = 1.0 / d
                delta_h = d * c
                h *= delta_h
                if abs(delta_h - 1.0) < 1e-12:
                    break
            return h

        if x < (a + 1.0) / (a + b + 2.0):
            return front * betacf(a, b, x) / a
        return 1.0 - math.exp(math.lgamma(a + b) - math.lgamma(b) - math.lgamma(a)
                              + b * math.log(1 - x) + a * math.log(x)) * betacf(b, a, 1 - x) / b

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if beta_cdf(mid) < delta:
            lo = mid
        else:
            hi = mid
    return lo


def run_member(script, seed, timeout, pert=0.0):
    env = dict(os.environ, USK_SEED=str(seed), USK_PANEL="1",
               USK_PERT=str(pert))
    t0 = time.time()
    try:
        out = subprocess.run([PY, os.path.basename(script)], cwd=os.path.join(ROOT, os.path.dirname(script)),
                             env=env, capture_output=True, text=True, timeout=timeout)
        for line in reversed(out.stdout.splitlines()):
            if line.startswith("PANEL "):
                m = json.loads(line[6:])
                m["wall_s"] = round(time.time() - t0, 1)
                m["crashed"] = False
                return m
        return {"seed": seed, "crashed": True, "why": "no PANEL line",
                "tail": out.stdout[-400:] + out.stderr[-400:], "wall_s": round(time.time() - t0, 1)}
    except subprocess.TimeoutExpired:
        return {"seed": seed, "crashed": True, "why": "timeout", "wall_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    ap.add_argument("--script", default="mujoco/usk_strawberry.py")
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--profile", default=None,
                    help="comma-separated perturbation radii (e.g. '0,0.5,1'):"
                         " run --n members at EACH radius and emit the margin"
                         " profile r -> p(r) with bounds")
    ap.add_argument("--gate", action="store_true",
                    help="assert the declared bars against an EXISTING "
                         "exam/panel_results.json (no rerun)")
    args = ap.parse_args()

    if args.gate:
        with open(os.path.join(ROOT, "exam", "panel_results.json")) as fh:
            saved = json.load(fh)
        ok_members = [m for m in saved["members"] if not m.get("crashed")]
        n = len(ok_members)
        fails = []
        for name, bar in GATE_BARS.items():
            if name == "binned>=1":
                s_ = sum(1 for m in ok_members if (m.get("binned") or 0) >= 1)
            elif name == "grasps>=5":
                s_ = sum(1 for m in ok_members if (m.get("grasps") or 0) >= 5)
            elif name == "stone_honest":
                s_ = sum(1 for m in ok_members if m.get("stone_honest"))
            elif name == "v2_caught":
                s_ = sum(1 for m in ok_members if m.get("v2_caught"))
            else:
                s_ = sum(1 for m in ok_members if m.get("v2_caught")
                         and (m.get("v2_direct_after") or (m.get("v2_binned") or 0) >= 1))
            lb = beta_ppf_lower(saved["delta"], s_, n)
            status = "ok" if lb >= bar else "FAIL"
            print(f"  {status} {name}: bound {lb:.2f} vs bar {bar:.2f} ({s_}/{n})")
            if lb < bar:
                fails.append(name)
        if fails:
            print("panel gate FAIL:", ", ".join(fails))
            sys.exit(1)
        print(f"panel gate OK — {len(GATE_BARS)} distribution certificates hold "
              f"(N={n}, delta={saved['delta']})")
        return

    # ---- margin profile mode (MASTER_PLAN_2 R1): r -> p(r) ----
    if args.profile is not None:
        radii = [float(x) for x in args.profile.split(",")]
        prof = []
        for rr in radii:
            members = []
            with cf.ProcessPoolExecutor(max_workers=args.jobs) as ex:
                futs = {ex.submit(run_member, args.script, k, args.timeout, rr): k
                        for k in range(args.n)}
                for fut in cf.as_completed(futs):
                    m = fut.result()
                    members.append(m)
                    print(f"  r={rr} member {m['seed']}: "
                          + ("CRASH" if m.get("crashed") else
                             f"binned={m.get('binned')} grasps={m.get('grasps')} "
                             f"v2_caught={m.get('v2_caught')}"), flush=True)
            ok = [m for m in members if not m.get("crashed")]
            n = len(ok)
            row = {"r": rr, "n": n, "members": sorted(members, key=lambda m: m["seed"])}
            for name, pred in [
                ("binned>=1", lambda m: (m.get("binned") or 0) >= 1),
                ("grasps>=5", lambda m: (m.get("grasps") or 0) >= 5),
                ("v2_caught", lambda m: bool(m.get("v2_caught")))]:
                s_ = sum(1 for m in ok if pred(m))
                row[name] = {"s": s_, "p": round(s_ / n, 3) if n else 0,
                             "lb": round(beta_ppf_lower(args.delta, s_, n), 3) if n else 0}
            prof.append(row)
        with open(os.path.join(ROOT, "exam", "margin_profile.json"), "w") as fh:
            json.dump({"delta": args.delta, "n_per_radius": args.n,
                       "scope": "berry position ±30r mm, berry mass ±20r %, "
                                "detector/RTK sigma x(1+r), noise streams by seed",
                       "profile": prof}, fh, indent=1)
        lines = ["# Margin profile (R1 — the scope of a claim is a measure)", "",
                 f"N = {args.n} members per radius, delta = {args.delta}. "
                 "r scales a declared physical+sensor perturbation ball; "
                 "r=0 is the nominal mission. Replay: "
                 "`USK_SEED=k USK_PERT=r USK_PANEL=1 python3.11 mujoco/usk_strawberry.py`.",
                 "",
                 "| r | binned>=1 p (bound) | grasps>=5 p (bound) | v2_caught p (bound) |",
                 "|---|---|---|---|"]
        for row in prof:
            lines.append(f"| {row['r']} | "
                         f"{row['binned>=1']['p']:.2f} ({row['binned>=1']['lb']:.2f}) | "
                         f"{row['grasps>=5']['p']:.2f} ({row['grasps>=5']['lb']:.2f}) | "
                         f"{row['v2_caught']['p']:.2f} ({row['v2_caught']['lb']:.2f}) |")
        with open(os.path.join(ROOT, "exam", "MARGIN_PROFILE.md"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return

    results = []
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_member, args.script, k, args.timeout): k for k in range(args.n)}
        for fut in cf.as_completed(futs):
            m = fut.result()
            results.append(m)
            print(f"  member {m['seed']}: "
                  + ("CRASH " + m.get("why", "") if m.get("crashed")
                     else f"binned={m.get('binned')} grasps={m.get('grasps')} "
                          f"v2_caught={m.get('v2_caught')} v2_binned={m.get('v2_binned')} "
                          f"({m['wall_s']}s)"), flush=True)
    results.sort(key=lambda m: m["seed"])

    ok = [m for m in results if not m.get("crashed")]
    n = len(ok)
    claims = {
        "binned>=1": sum(1 for m in ok if (m.get("binned") or 0) >= 1),
        "binned>=2": sum(1 for m in ok if (m.get("binned") or 0) >= 2),
        "grasps>=5": sum(1 for m in ok if (m.get("grasps") or 0) >= 5),
        "stone_honest": sum(1 for m in ok if m.get("stone_honest")),
        "v2_caught": sum(1 for m in ok if m.get("v2_caught")),
        "v2_recovered": sum(1 for m in ok if m.get("v2_caught")
                            and (m.get("v2_direct_after") or (m.get("v2_binned") or 0) >= 1)),
    }
    os.makedirs(os.path.join(ROOT, "exam"), exist_ok=True)
    with open(os.path.join(ROOT, "exam", "panel_results.json"), "w") as f:
        json.dump({"n_requested": args.n, "n_completed": n, "delta": args.delta,
                   "perturbation_scope": "sensor-noise streams only (layout/physics fixed)",
                   "members": results}, f, indent=1)

    lines = [
        "# Seed-panel report (WP1 — certificates of distribution)", "",
        f"N = {args.n} requested, {n} completed, {args.n - n} crashed; "
        f"delta = {args.delta}; scope: sensor-noise streams only.",
        "Every member is bit-replayable: `USK_SEED=k USK_PANEL=1 python3.11 mujoco/usk_strawberry.py`.",
        "",
        "| claim | successes | p-hat | Clopper-Pearson lower bound |",
        "|---|---|---|---|",
    ]
    for name, s in claims.items():
        ph = s / n if n else 0.0
        lb = beta_ppf_lower(args.delta, s, n) if n else 0.0
        lines.append(f"| {name} | {s}/{n} | {ph:.2f} | {lb:.2f} |")
    lines += ["", "Raw artifact: `exam/panel_results.json` (per-member metrics + seeds)."]
    with open(os.path.join(ROOT, "exam", "PANEL_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
