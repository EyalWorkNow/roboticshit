#!/usr/bin/env python3
"""USK one-shot on the public LIBERO benchmark (external validation).

Claim under test, on someone else's benchmark, someone else's robot stack
(robosuite OSC + Panda), someone else's success predicates:

    ONE demonstration per task -> autonomous execution on FRESH initial
    states. Published LIBERO baselines train on 50 demonstrations per task.

Method (declared port of the USK one-shot semantics):
  DEMO     a single scripted kinesthetic demonstration is executed on init
           state 0 of a task; the recorder keeps end-effector poses and
           gripper events, and the poses of the objects involved AT those
           events (what a dragged demo gives the robot).
  EXTRACT  the grasp pose is stored relative to the TARGET OBJECT's frame,
           the release pose relative to the RECEPTACLE's frame; the raw
           trajectory is discarded (frames, not paths).
  EXECUTE  on a fresh init state the program re-resolves both frames from
           the new observed poses and runs. Success is judged by LIBERO's
           own goal predicates, never by us.

Honesty notes: observations are the benchmark's ground-truth object poses
(the state modality LIBERO exposes); image-based baselines solve a harder
perception problem. We compare demonstration COUNT, not perception stacks,
and say so.

Run (inside the libero venv):
  external/libero-venv/bin/python mujoco/usk_libero.py [--tasks 5] [--inits 10]
"""
import os
import sys
import numpy as np

sys.path.insert(0, "/Users/eyalatiya/Desktop/botproject/external/LIBERO")
from libero.libero import benchmark, get_libero_path            # noqa: E402
from libero.libero.envs import OffScreenRenderEnv               # noqa: E402


# ---------------- low-level OSC servoing ----------------
def step_to(env, obs, target, grip, steps=60, tol=0.01, record=None):
    """Drive the OSC end-effector to an absolute position target."""
    for _ in range(steps):
        pos = obs["robot0_eef_pos"]
        err = np.asarray(target) - pos
        if np.linalg.norm(err) < tol:
            break
        a = np.zeros(7)
        a[:3] = np.clip(err * 8.0, -1.0, 1.0)
        a[6] = grip
        obs, _, done, _ = env.step(a)
        vtick(env)
        if record is not None:
            record.append((pos.copy(), grip))
    return obs


def set_grip(env, obs, grip, steps=12):
    for _ in range(steps):
        a = np.zeros(7)
        a[6] = grip
        obs, _, _, _ = env.step(a)
        vtick(env)
    return obs


def parse_objects(task_lang, obs):
    """'pick up the alphabet soup and place it in the basket' ->
    (object_key, receptacle_key), matched against observation keys."""
    lang = task_lang.lower()
    words = lang.replace("pick up the ", "").split(" and place it in the ")
    obj_name = words[0].strip().replace(" ", "_")
    rec_name = words[1].strip().replace(" ", "_")
    obj_key = rec_key = None
    for k in obs.keys():
        if k.endswith("_pos"):
            if obj_name in k and "robot" not in k and "eef" not in k:
                obj_key = k
            if rec_name in k and "robot" not in k and "eef" not in k:
                rec_key = k
    return obj_key, rec_key


# ---------------- the one-shot program ----------------
class Program:
    """Grasp offset in the object frame, release offset in the receptacle
    frame (position-only; LIBERO objects here are grasp-symmetric)."""

    def __init__(self):
        self.grasp_rel = None
        self.lift_z = None
        self.release_rel = None

    def learn(self, grasp_ee, obj_pos, release_ee, rec_pos, lift_z):
        self.grasp_rel = np.asarray(grasp_ee) - np.asarray(obj_pos)
        self.release_rel = np.asarray(release_ee) - np.asarray(rec_pos)
        self.lift_z = lift_z


def grasp_depth_search(env, obs, obj, z0=0.02, tries=4):
    """Close; an empty close (gap ~ 0) means the pads passed ABOVE a flat
    object — reopen and descend 12 mm, until something is truly between
    the fingers. The successful depth is RETURNED and remembered by the
    program: the demo discovers it once, execution reuses it."""
    z = z0
    for _ in range(tries):
        obs = step_to(env, obs, obj + np.array([0, 0, z]), -1.0, 80,
                      tol=0.008)
        obs = set_grip(env, obs, 1.0, 15)
        if float(np.abs(obs["robot0_gripper_qpos"]).sum()) > 0.012:
            return obs, z
        obs = set_grip(env, obs, -1.0, 10)
        z -= 0.012
    return obs, None


def demonstrate(env, obs, obj_key, rec_key):
    """One scripted kinesthetic demo; returns the extracted Program."""
    obj = obs[obj_key].copy()
    rec = obs[rec_key].copy()
    hover = obj + np.array([0, 0, 0.18])
    obs = step_to(env, obs, hover, -1.0, 80)
    obs, depth = grasp_depth_search(env, obs, obj)
    if depth is None:
        return None, False
    grasp_ee = obs["robot0_eef_pos"].copy()
    lift = grasp_ee + np.array([0, 0, 0.22])
    obs = step_to(env, obs, lift, 1.0, 60)
    above = rec + np.array([0, 0, 0.30])
    obs = step_to(env, obs, above, 1.0, 100, tol=0.02)
    drop = rec + np.array([0, 0, 0.16])
    obs = step_to(env, obs, drop, 1.0, 60, tol=0.015)
    release_ee = obs["robot0_eef_pos"].copy()
    obs = set_grip(env, obs, -1.0, 15)
    obs = step_to(env, obs, drop + np.array([0, 0, 0.15]), -1.0, 40, tol=0.02)
    prog = Program()
    prog.learn(np.array([obj[0], obj[1], obj[2] + depth]), obj,
               release_ee, rec, 0.22)
    ok = env.check_success() if hasattr(env, "check_success") else \
        env.env._check_success()
    return prog, bool(ok)


def execute(env, obs, prog, obj_key, rec_key):
    """Run the program on a FRESH init: re-resolve frames, act, let LIBERO
    judge. Grasp verified by gripper gap; one retry with a fresh look."""
    for attempt in range(2):
        obj = obs[obj_key].copy()
        rec = obs[rec_key].copy()
        g = obj + prog.grasp_rel
        obs = step_to(env, obs, g + np.array([0, 0, 0.16]), -1.0, 80)
        obs, depth = grasp_depth_search(env, obs, obj,
                                        z0=float(prog.grasp_rel[2]), tries=3)
        if depth is None:
            continue
        obs = step_to(env, obs, np.array([g[0], g[1],
                                          obj[2] + depth + prog.lift_z]),
                      1.0, 60)
        gap = float(np.abs(obs["robot0_gripper_qpos"]).sum())
        if gap > 0.012:                     # verified under load, post-lift
            break
        obs = set_grip(env, obs, -1.0, 10)
    r = rec + prog.release_rel
    obs = step_to(env, obs, np.array([r[0], r[1], r[2] + 0.14]), 1.0, 100,
                  tol=0.02)
    obs = step_to(env, obs, r, 1.0, 60, tol=0.015)
    obs = set_grip(env, obs, -1.0, 15)
    obs = step_to(env, obs, r + np.array([0, 0, 0.15]), -1.0, 40, tol=0.02)
    for _ in range(20):                     # settle
        obs, _, _, _ = env.step(np.zeros(7))
    ok = env.check_success() if hasattr(env, "check_success") else \
        env.env._check_success()
    return bool(ok)


VIDEO = {"writer": None, "every": 4, "n": 0}


def vtick(env):
    if VIDEO["writer"] is None:
        return
    VIDEO["n"] += 1
    if VIDEO["n"] % VIDEO["every"]:
        return
    img = env.env.sim.render(camera_name="agentview", height=512, width=512)
    VIDEO["writer"].append_data(img[::-1])


def run_task(bench, tid, n_inits):
    task = bench.get_task(tid)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder,
                        task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128,
                             camera_widths=128)
    # torch>=2.6 defaults weights_only=True and refuses these files; they
    # come from the official LIBERO repo we cloned (trusted source)
    import torch
    init_path = os.path.join(get_libero_path("init_states"),
                             task.problem_folder, task.init_states_file)
    inits = torch.load(init_path, weights_only=False)
    env.reset()
    env.set_init_state(inits[0])
    obs = env.env._get_observations(force_update=True)
    obj_key, rec_key = parse_objects(task.language, obs)
    if obj_key is None or rec_key is None:
        env.close()
        return None, f"could not parse objects from '{task.language}'"
    prog, demo_ok = demonstrate(env, obs, obj_key, rec_key)
    if prog is None:
        env.close()
        return (False, 0), task.language + " (demo grasp search exhausted)"
    wins = 0
    for i in range(1, 1 + n_inits):
        env.reset()
        env.set_init_state(inits[i % len(inits)])
        obs = env.env._get_observations(force_update=True)
        try:
            ok = execute(env, obs, prog, obj_key, rec_key)
        except Exception as ex:            # noqa: BLE001
            ok = False
        wins += bool(ok)
    env.close()
    return (demo_ok, wins), task.language


def main():
    n_tasks = 5
    n_inits = 10
    if "--tasks" in sys.argv:
        n_tasks = int(sys.argv[sys.argv.index("--tasks") + 1])
    if "--inits" in sys.argv:
        n_inits = int(sys.argv[sys.argv.index("--inits") + 1])
    if "--video" in sys.argv:
        import imageio
        path = sys.argv[sys.argv.index("--video") + 1]
        VIDEO["writer"] = imageio.get_writer(path, fps=25, codec="libx264",
                                             quality=8, macro_block_size=1)
    bench = benchmark.get_benchmark_dict()["libero_object"]()
    total = 0
    per = []
    for tid in range(n_tasks):
        res, lang = run_task(bench, tid, n_inits)
        if res is None:
            print(f"task {tid}: SKIP ({lang})")
            continue
        demo_ok, wins = res
        total += wins
        per.append((tid, wins))
        print(f"task {tid}: demo {'ok' if demo_ok else 'FAILED'}, "
              f"{wins}/{n_inits} fresh inits | {lang}")
    print(f"LIBERO-Object: {total}/{n_tasks * n_inits} episodes from ONE "
          f"demo per task (baselines train on 50 demos/task)")
    if VIDEO["writer"] is not None:
        VIDEO["writer"].close()
        print("video written")


if __name__ == "__main__":
    main()
