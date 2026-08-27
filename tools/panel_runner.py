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


def run_member(script, seed, timeout):
    env = dict(os.environ, USK_SEED=str(seed), USK_PANEL="1")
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
    args = ap.parse_args()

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
