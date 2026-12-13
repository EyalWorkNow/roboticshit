"""Teach or recall a named Panda placement in MuJoCo, one episode at a time."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mujoco"))
import usk_oneshot_panda as panda
from usk_panda_task import recall, task_key, teach
from usk_task_memory import TaskMemory


TOLERANCE_MM = 12.


def scene(seed):
    rng = np.random.default_rng(seed)
    return dict(seed=seed,
                cube_xy_yaw=rng.uniform([.34, .23, -.55], [.48, .39, .55]).tolist(),
                plat_xy_yaw=rng.uniform([.48, -.16, -.55], [.62, -.04, .55]).tolist())


def score(robot, target=None):
    """External evaluation after motion. A run without a label only tests landing."""
    data = robot.data
    cube = data.xpos[robot.cube]
    delta = cube - data.xpos[robot.plat]
    local = (data.xmat[robot.plat].reshape(3, 3).T @ delta)[:2]
    landed = bool(np.linalg.norm(delta[:2]) < .05 and abs(cube[2] - .047) < .02)
    warnings = int(sum(data.warning.number))
    row = dict(actual_xy_m=local.tolist(), on_platform=landed, warnings=warnings)
    if target is not None:
        error = float(np.linalg.norm(local - target) * 1000)
        row.update(target_xy_m=list(target), error_mm=error,
                   success=landed and error <= TOLERANCE_MM and not warnings)
    return row


def teach_placement(robot, memory, task, context, goal, seed):
    """The teacher controls the aim. Only measured contact poses enter the RBF."""
    if not np.isfinite(goal).all() or np.linalg.norm(goal) > .040:
        raise ValueError("teaching aim must be within 40 mm of platform center")
    memory.predict(task_key(task), context)  # validate input before motion
    robot.reset(seed=seed)
    try:
        program = panda._demonstrate_at(robot, None, goal)
    except AssertionError as exc:
        return None, dict(success=False, reason=str(exc))
    row = score(robot, goal)
    if row["success"]:
        row["learning"] = teach(memory, task, context, program)
    return program, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["teach", "inspect", "run"])
    parser.add_argument("--memory", required=True, type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--feature", metavar="NAME=VALUE", action="append", default=[])
    parser.add_argument("--aim-mm", metavar=("X", "Y"), nargs=2, type=float)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (args.action == "teach") != (args.aim_mm is not None):
        parser.error("--aim-mm is required for teaching and forbidden during recall")
    try:
        context = {}
        for feature in args.feature:
            name, sep, value = feature.partition("=")
            if not sep or name in context:
                raise ValueError("provide distinct --feature NAME=VALUE pairs")
            context[name] = float(value)
        if args.action == "teach":
            memory = TaskMemory.load(args.memory) if args.memory.exists() else TaskMemory()
            _, result = teach_placement(panda.Panda(), memory, args.task, context,
                                        np.array(args.aim_mm) / 1000., args.seed)
            if result.get("learning") in {"grew", "updated", "relearned", "conflict"}:
                memory.save(args.memory)
            ok = result.get("learning") in {"grew", "updated", "relearned"}
        else:
            memory = TaskMemory.load(args.memory)
            trace = [] if args.action == "inspect" else None
            program = recall(memory, args.task, context, trace=trace)
            result = dict(release_xy_m=program.release_off[:2].tolist())
            if trace is not None:
                result["layers"] = trace
                ok = True
            else:
                robot = panda.Panda()
                robot.reset(**scene(args.seed))
                executed, message = panda.execute(robot, program)
                result.update(score(robot), execution=message)
                ok = executed and result["on_platform"] and not result["warnings"]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(task=args.task, context=context, memory=memory.summary(),
                          result=result), indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
