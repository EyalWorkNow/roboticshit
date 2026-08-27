#!/usr/bin/env python3
"""USK comprehensive capability exam — runs EVERY validation layer and writes
exam/EXAM_REPORT.md. Layers: (1) 23 C++ falsification-gate suites,
(2) N=50 multi-seed statistics, (3) MuJoCo foreign-engine bridge,
(4) MuJoCo real-contact gripper, (5) real UR5e (MuJoCo Menagerie).
Run: python3 exam/run_exam.py   (expects clang++ and python3.11+mujoco)"""
import subprocess, sys, os, time, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/opt/homebrew/bin/python3.11"
SUITES = ["philox","se3","l1_sim","l2_sim","vsa","l4_demo","e2e_oneshot","gauntlet",
          "screw","adaptive_physics","arm_adaptive","arm_lab","arm_teach","arm3d",
          "arm3d_lab","walker","spatial_rne","epistemic","certificate","skill_algebra","curriculum","corpus","minting"]

def sh(cmd, cwd=ROOT, timeout=1800):
    t0 = time.time()
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True,
                       timeout=timeout)
    return r.returncode == 0, r.stdout + r.stderr, time.time() - t0

rows, details = [], []

# 1) C++ gates
ok_all, n_ok = True, 0
for t in SUITES:
    ok, out, dt = sh(f"clang++ -std=c++20 -O2 -Iinclude -Itests tests/test_{t}.cpp "
                     f"-o build/test_{t} && ./build/test_{t}")
    n_ok += ok
    ok_all &= ok
    if not ok:
        details.append(f"### FAILED test_{t}\n```\n{out[-1500:]}\n```")
rows.append(("C++ falsification gates (23 suites)", f"{n_ok}/23", ok_all))

# 2) N=50 statistics
ok, out, dt = sh("clang++ -std=c++20 -O2 -Iinclude tools/paper_stats.cpp -o build/paper_stats "
                 "&& ./build/paper_stats 50", timeout=3600)
rows.append(("Multi-seed statistics (N=50, 6 experiments)", "pass" if ok else "FAIL", ok))
details.append("### N=50 statistics\n```\n" + out[-2200:] + "\n```")

# 3-5) MuJoCo layers
for name, script in [("MuJoCo foreign-engine bridge (M1-M4)", "usk_mujoco_bridge.py"),
                     ("MuJoCo real-contact gripper (G1-G3)", "usk_mujoco_gripper.py"),
                     ("Real UR5e planar subspace (R1-R3)", "usk_ur5e.py"),
                     ("FULL 6-DOF UR5e, GENERATED regressor (U1-U2)", "usk_spatial_ur5e.py"),
                     ("STRUCTURE DISCOVERY from one IMU (D1-D2)", "usk_discover.py"),
                     ("SD2 body-agnostic engine: UR5e config", "usk_sd2_ur5e.py"),
                     ("SD2 body-agnostic engine: Panda 7-DOF (P1-P2)", "usk_sd2_panda.py"),
                     ("SD3 sabotage: bend localized + seize survived", "usk_sd3_sabotage.py"),
                     ("WP4 corpus transfer: ur5e claim compounds on panda", "usk_transfer.py")]:
    ok, out, dt = sh(f"{PY} {script}", cwd=os.path.join(ROOT, "mujoco"), timeout=3600)
    rows.append((name, "pass" if ok else "FAIL", ok))
    details.append(f"### {name}\n```\n{out[-1600:]}\n```")

# WP2: distribution gates — the declared Clopper-Pearson bars must hold
# against the recorded seed panel (regenerate with tools/panel_runner.py)
if os.path.exists(os.path.join(ROOT, "exam", "panel_results.json")):
    ok, out, dt = sh(f"{PY} tools/panel_runner.py --gate", cwd=ROOT, timeout=120)
    rows.append(("WP2 seed-panel distribution gates (N=30)", "pass" if ok else "FAIL", ok))
    details.append(f"### WP2 panel gates\n```\n{out[-900:]}\n```")

# WP7: the dossier is generated from the corpus the transfer layer just
# wrote, then re-verified by the INDEPENDENT validator (no USK imports)
ok, out, dt = sh(f"{PY} tools/dossier.py && {PY} tools/validate_dossier.py",
                 cwd=ROOT, timeout=300)
rows.append(("WP7 dossier: generated + externally validated", "pass" if ok else "FAIL", ok))
details.append(f"### WP7 dossier\n```\n{out[-1200:]}\n```")

stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
git = subprocess.run("git rev-parse --short HEAD", shell=True, cwd=ROOT,
                     capture_output=True, text=True).stdout.strip()
ok_total = all(r[2] for r in rows)
with open(os.path.join(ROOT, "exam", "EXAM_REPORT.md"), "w") as f:
    f.write(f"# USK Capability Exam — {stamp} (commit {git})\n\n")
    f.write(f"**Overall: {'PASS' if ok_total else 'FAIL'}**\n\n")
    f.write("| Layer | Result | |\n|---|---|---|\n")
    for name, res, ok in rows:
        f.write(f"| {name} | {res} | {'✅' if ok else '❌'} |\n")
    f.write("\n" + "\n\n".join(details) + "\n")
print(("PASS" if ok_total else "FAIL"), "— exam/EXAM_REPORT.md written")
sys.exit(0 if ok_total else 1)
