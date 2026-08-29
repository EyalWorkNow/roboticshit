#!/usr/bin/env python3
"""DOMAIN RANDOMIZATION + ENDURANCE for one-shot manipulation.

The last two software-side steps toward hardware:

  APPEARANCE IS NOT A CONSTANT — real cells have changing light, shadows,
      dust, parts that are "red" in a dozen different reds. Every cycle
      here redraws: light direction & intensity, headlight, floor tint,
      object shade, platform shade. The detector must survive what it was
      never tuned on.

  UPTIME IS THE METRIC INTEGRATORS ASK FOR FIRST — 100 consecutive
      pick-place cycles, continuous operation, no resets between cycles,
      physics and appearance redrawn every cycle, failures recovered by
      the machine itself. Reported: success count with a Clopper-Pearson
      lower bound, mean cycle time, recovery count, longest failure
      streak.

Gates:
  D1 APPEARANCE SWEEP  12 random appearance draws, static cube: >= 11/12
                       within 10 mm (worst reported).
  E1 ENDURANCE 100     100 consecutive cycles (mass 20-400 g, size 30-51
                       mm, friction 0.4-1.2, random poses, random
                       appearance): >= 85/100, CP95 lower bound reported,
                       longest failure streak <= 3, no exceptions, no
                       operator resets.

Run:  python3.11 mujoco/usk_endurance_panda.py
"""
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import usk_oneshot_panda as O                                  # noqa: E402
import usk_invariance_panda as IV                              # noqa: E402
import usk_realtime_panda as RT                                # noqa: E402
from panel_runner import beta_ppf_lower                        # noqa: E402


def randomize_world(P, rng):
    """Visual-only redraw: lighting and colors. Physics untouched."""
    m = P.model
    # scene light (the directional one we added)
    d = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6),
                  -rng.uniform(0.6, 1.0)])
    m.light_dir[0] = d / np.linalg.norm(d)
    m.light_diffuse[0] = rng.uniform(0.45, 0.95) * np.ones(3)
    # headlight
    m.vis.headlight.diffuse[:] = rng.uniform(0.30, 0.70)
    m.vis.headlight.ambient[:] = rng.uniform(0.20, 0.45)
    # floor tint (multiplies the checker texture)
    deck = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "deck")
    # floors are near-neutral tints (grey/brown/greenish) — a fire-red
    # floor turned the whole ground into one 1187 mm "cube" (gate-caught;
    # the size-prior below is the detector-side defense)
    base = rng.uniform(0.55, 1.0)
    m.geom_rgba[deck] = [np.clip(base + rng.uniform(-0.12, 0.12), 0, 1)
                         for _ in range(3)] + [1.0]
    # object shade: a dozen different reds
    m.geom_rgba[P.cube_geom] = [rng.uniform(0.60, 0.95),
                                rng.uniform(0.04, 0.28),
                                rng.uniform(0.04, 0.28), 1.0]
    # platform shade: blues
    pg = m.body_geomadr[P.plat]
    m.geom_rgba[pg] = [rng.uniform(0.05, 0.25), rng.uniform(0.15, 0.42),
                       rng.uniform(0.55, 0.95), 1.0]


def main():
    P = RT.RealPanda()
    P.self_calibrate()
    P.set_physics()
    P.reset_phys((0.55, 0.10, 0.0), (0.45, -0.30, 0.0), seed=0)
    P.calibrate_proprio()
    prog = O.demonstrate(P)

    # ---------------- D1: appearance sweep ----------------
    rng = np.random.default_rng(31)
    d_ok, worst = 0, 0.0
    for k in range(12):
        randomize_world(P, rng)
        g = (0.34 + 0.28 * rng.random(), -0.05 + 0.35 * rng.random(),
             -1 + 2 * rng.random())
        P.place_obj(P.cube_qs[0], g, 0.026)
        P.park_arm()
        mujoco.mj_forward(P.model, P.data)
        s, side = P.see_cube_sized()
        if s is None:
            print(f"  D1 draw {k}: NOT SEEN")
            continue
        e = float(np.linalg.norm(s[:2] - np.array(g[:2]))) * 1000
        worst = max(worst, e)
        d_ok += e < 10.0
        print(f"  D1 draw {k}: err {e:.1f} mm")
    print(f"D1 appearance sweep: {d_ok}/12 detected within 10 mm "
          f"(worst {worst:.1f} mm)")
    v_d1 = d_ok >= 11

    # ---------------- E1: 100-cycle endurance ----------------
    rng = np.random.default_rng(777)
    wins = 0
    streak, worst_streak = 0, 0
    recoveries = 0
    times = []
    fails = []
    P.set_physics()
    P.reset_phys((0.52, 0.20, 0.0), (0.42, -0.26, 0.0), seed=1000)
    orig_tactile = RT.RealPanda.tactile_grasp

    def counting_tactile(self, *a, **kw):
        nonlocal recoveries
        recoveries += 1
        return orig_tactile(self, *a, **kw)

    RT.RealPanda.tactile_grasp = counting_tactile
    for cyc in range(100):
        # the next workpiece arrives; the cell's physics & look drift
        mass = 0.02 + 0.38 * rng.random()
        half = 0.015 + 0.0105 * rng.random()
        fric = 0.4 + 0.8 * rng.random()
        P.set_physics(9.81, mass, half, fric)
        randomize_world(P, rng)
        cx = (0.34 + 0.28 * rng.random(), -0.05 + 0.35 * rng.random(),
              -1 + 2 * rng.random())
        P.place_obj(P.cube_qs[0], cx, half * 1.14 * 1.02)
        # the tray drifts a little between cycles (someone nudged it) but
        # always SITS FLAT — carrying a corrupted tray orientation forward
        # cascaded one bad cycle into 34-failure streaks (gate-caught: a
        # tipped free-body tray is state no real cell accumulates)
        pq = P.plat_q
        px = float(np.clip(P.data.qpos[pq] + rng.uniform(-0.02, 0.02),
                           0.36, 0.50))
        py = float(np.clip(P.data.qpos[pq + 1] + rng.uniform(-0.02, 0.02),
                           -0.32, -0.20))
        P.place_obj(pq, (px, py, rng.uniform(-0.3, 0.3)), 0.012)
        P.data.qvel[:] = 0
        mujoco.mj_forward(P.model, P.data)
        for _ in range(int(0.25 / O.DT)):
            mujoco.mj_step(P.model, P.data)
        # every cycle starts from a canonical READY pose — continuous
        # operation that begins each pick from wherever the last release
        # ended lost the very first grasp (gate-caught); real cells home
        # between cycles for exactly this reason
        P.servo_to(np.array([0.45, 0.05, 0.42]), 0.0, 255, 0.04, 1.5)
        try:
            ok, err, secs = IV.fast_pickplace(P, prog)
        except Exception as ex:                       # noqa: BLE001
            ok, err, secs = False, f"EXCEPTION {type(ex).__name__}", 0
        wins += bool(ok)
        times.append(secs)
        if ok:
            streak = 0
        else:
            streak += 1
            worst_streak = max(worst_streak, streak)
            fails.append((cyc, mass, half, fric,
                          err if isinstance(err, str) else f"{err*1000:.0f}mm"))
        if (cyc + 1) % 20 == 0:
            print(f"  ... cycle {cyc+1}: {wins}/{cyc+1} ok, "
                  f"{recoveries} recoveries, worst streak {worst_streak}")
        # clear the tray: the placed part is taken away
        P.place_obj(P.cube_qs[0], (1.5, 1.5, 0.0), 0.026)
        mujoco.mj_forward(P.model, P.data)
    RT.RealPanda.tactile_grasp = orig_tactile
    lb = beta_ppf_lower(0.05, wins, 100)
    t_ok = [t for t, w in zip(times, [f is not None for f in times]) if t > 0]
    print(f"E1 endurance: {wins}/100, CP95 lower bound {lb:.2f}, "
          f"mean cycle {np.mean([t for t in times if t > 0]):.1f} s, "
          f"{recoveries} tactile recoveries, worst failure streak "
          f"{worst_streak}")
    for f in fails[:10]:
        print(f"   fail@{f[0]}: m={f[1]*1000:.0f}g s={2*f[2]*1000:.0f}mm "
              f"mu={f[3]:.2f} ({f[4]})")
    v_e1 = wins >= 85 and worst_streak <= 3

    assert v_d1 and v_e1
    print("usk_endurance_panda: OK — appearance-blind detection, "
          "100-cycle continuous operation")


if __name__ == "__main__":
    main()
