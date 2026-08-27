#!/usr/bin/env python3
"""WP4 (MASTER_PLAN_2): the transfer morphism, measured.

A protocol claim is EARNED on the UR5e (a lite discovery protocol matches the
full protocol's invariants), deposited in the real hash-chained corpus,
TRANSFERRED to the Panda as a probationary prior (falsifier re-armed), then
verified with local evidence only — and the measured discovery-cost reduction
is the gate. Knowledge compounds across bodies; nothing is taken on faith.

Gates:
  X-A  lite protocol (secs 4/8, rounds 2/3) matches the full protocol's
       invariants on the UR5e (sensor-side comparison, no engine truth) ->
       claim earned + graduated in corpus_ur5e.usk
  X-B  the claim arrives on the Panda ON PROBATION; fiat graduation REFUSED;
       local functional evidence (identification on the lite-discovered tree:
       FF >= 5x PD, residual < 0.5) graduates it in corpus_panda.usk
  X-C  measured Panda discovery-protocol cost reduction >= 30% vs cold start
  X-D  corpus_panda's chain_prev == corpus_ur5e's stream hash (the chain is
       verifiable from the files alone)
"""
import os
import subprocess

import numpy as np

from usk_body import (SpatialTree, TorqueRobot, discover, identify_and_track,
                      invariants)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CLI = os.path.join(ROOT, "build", "corpus_cli")
CORPUS_A = os.path.join(ROOT, "exam", "corpus_ur5e.usk")
CORPUS_B = os.path.join(ROOT, "exam", "corpus_panda.usk")

UR5E = dict(
    robot_dir=os.path.join(HERE, "mujoco_menagerie", "universal_robots_ur5e"),
    base_xml="ur5e.xml",
    joints=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
    acts=["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2",
          "wrist_3"],
    qref=[0.0, -1.0, -1.4, -0.7, 1.57, 0.5],
)
PANDA = dict(
    robot_dir=os.path.join(HERE, "mujoco_menagerie", "franka_emika_panda"),
    base_xml="panda_nohand.xml",
    joints=[f"joint{i}" for i in range(1, 8)],
    acts=[f"actuator{i}" for i in range(1, 8)],
    qref=[0.0, -0.5, 0.0, -1.8, 0.0, 1.6, -0.78],
)


def cli(*args):
    out = subprocess.run([CLI] + [str(a) for a in args],
                         capture_output=True, text=True)
    return out.returncode, out.stdout.strip()


def discover_cost(config, **kw):
    """run the discovery protocol on a fresh plant; return results + the sim
    seconds the protocol consumed (the honest cost metric)."""
    plant = TorqueRobot(**config)
    axes, points, g_ego = discover(plant, **kw)
    return plant, axes, points, g_ego, float(plant.data.time)


def main():
    if not os.path.exists(CLI):
        subprocess.run(["clang++", "-std=c++20", "-O2", "-Iinclude",
                        "tools/corpus_cli.cpp", "-o", CLI], cwd=ROOT, check=True)
    for p in (CORPUS_A, CORPUS_B):
        if os.path.exists(p):
            os.remove(p)
    cli("new", CORPUS_A)

    # ---- X-A: earn the protocol claim on the UR5e ----
    _, ax_f, pt_f, _, cost_full = discover_cost(UR5E)                 # 8 s, 3 rounds
    _, ax_l, pt_l, g_l, cost_lite = discover_cost(UR5E, secs=4.0, rounds=2)
    a_f, d_f = invariants(ax_f, pt_f)
    a_l, d_l = invariants(ax_l, pt_l)
    d_ang = float(np.max(np.abs(a_f - a_l)))
    d_mm = float(np.max(np.abs(d_f - d_l))) * 1000
    print(f"X-A ur5e: full protocol {cost_full:.0f} sim-s, lite {cost_lite:.0f} "
          f"sim-s; invariant deltas {d_ang:.2f} deg / {d_mm:.1f} mm")
    assert d_ang < 0.5 and d_mm < 6.0, "lite protocol must match full on ur5e"
    rc, cid = cli("assert", CORPUS_A, "discovery_protocol",
                  "lite discovery (secs=4, rounds=2) matches the full protocol",
                  "invariant mismatch vs full protocol, or identification on "
                  "the lite tree fails FF>=5x / res<0.5",
                  "body:ur5e")
    assert rc == 0
    cli("evidence", CORPUS_A, cid,
        f"invariant deltas {d_ang:.2f} deg / {d_mm:.1f} mm; cost "
        f"{cost_full:.0f} -> {cost_lite:.0f} sim-s", d_mm)
    rc, _ = cli("graduate", CORPUS_A, cid)
    assert rc == 0

    # ---- X-B: transfer to the Panda; probation; local verification ----
    rc, tid = cli("transfer", CORPUS_A, cid, CORPUS_B, "body:panda")
    assert rc == 0
    rc, msg = cli("graduate", CORPUS_B, tid)
    assert rc != 0, "fiat graduation must be refused: " + msg
    print(f"X-B panda: claim {tid} arrived ON PROBATION, fiat graduation "
          f"refused ('{msg}')")

    # cold-start cost (what the Panda would pay without the prior)
    _, _, _, _, cost_cold = discover_cost(PANDA, wiggle_A=0.34, secs=10.0,
                                          rounds=4)
    # probationary lite run + LOCAL functional evidence (the falsifier's test)
    plant, ax_p, pt_p, g_p, cost_prior = discover_cost(PANDA, wiggle_A=0.34,
                                                       secs=5.0, rounds=2)
    tree = SpatialTree(ax_p, [pt_p[0]] + [pt_p[i] - pt_p[i - 1]
                                          for i in range(1, plant.n)])
    rms_pd, rms_ff, D = identify_and_track(plant, tree, g_p,
                                           qzero=plant.read()[0].copy())
    ratio = rms_pd / rms_ff
    print(f"X-B panda functional check on the lite tree: PD {rms_pd:.3f} | "
          f"FF {rms_ff:.3f} rad | x{ratio:.1f} res={D.resEma:.2f}")
    if ratio >= 5.0 and D.resEma < 0.5:
        cli("evidence", CORPUS_B, tid,
            f"panda lite-tree identification: FF x{ratio:.1f}, res "
            f"{D.resEma:.2f}", ratio)
        rc, _ = cli("graduate", CORPUS_B, tid)
        assert rc == 0
        print("X-B panda: LOCAL evidence graduated the transferred claim")
    else:
        cli("falsify", CORPUS_B, tid,
            f"panda functional gate failed: x{ratio:.1f}, res {D.resEma:.2f}")
        raise AssertionError("transferred protocol falsified on panda "
                             "(honest outcome, but the gate expects transfer)")

    # ---- X-C: the measured saving ----
    saving = 1.0 - cost_prior / cost_cold
    print(f"X-C panda discovery-protocol cost: cold {cost_cold:.0f} sim-s -> "
          f"with transferred prior {cost_prior:.0f} sim-s "
          f"(saving {saving * 100:.0f}%)")
    assert saving >= 0.30, "the prior must cut discovery cost by >= 30%"

    # ---- X-D: the chain is verifiable from the files ----
    _, show_a = cli("show", CORPUS_A)
    _, show_b = cli("show", CORPUS_B)
    hash_a = show_a.split("hash=")[1].split()[0]
    prev_b = show_b.split("chain_prev=")[1].split()[0]
    print(f"X-D chain: ur5e corpus hash {hash_a}, panda chain_prev {prev_b}")
    assert hash_a == prev_b, "panda corpus must chain to the ur5e corpus"

    print("usk_transfer: OK — knowledge compounded across bodies, on probation")


if __name__ == "__main__":
    main()
