"""Frozen Panda placements before and after adding a task and a variable."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from panda_task import TOLERANCE_MM, scene, score, teach_placement
import usk_oneshot_panda as panda
from usk_panda_task import recall
from usk_task_memory import TaskMemory


TRAIN = (-.8, .8)
HELD_OUT = (-.4, .4)


def goal(task, context):
    """Teacher/evaluator only. The network never sees this mapping."""
    if task == "A":
        return (-.030, 0.)
    return (.040 * context.get("lane", 0.), .040 * context["dial"])


def sources():
    root = Path(__file__).resolve().parents[1]
    files = ["tools/task_memory_trial.py", "tools/panda_task.py", "mujoco/usk_oneshot_panda.py",
             "mujoco/usk_task_memory.py", "mujoco/usk_growing_memory.py", "mujoco/usk_panda_task.py"]
    return {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files}


def run(output, seeds):
    output.mkdir(parents=True, exist_ok=False)
    robot = panda.Panda()
    memory = TaskMemory()
    scenes = [scene(seed) for seed in seeds]
    demos, trials = [], []
    report = dict(tolerance_mm=TOLERANCE_MM, scenes=scenes, demonstrations=demos, trials=trials,
                  sources=sources(), mujoco=panda.mujoco.__version__, numpy=np.__version__,
                  scope="Scripted contact demonstrations and relocated simulated placements")

    def demonstrate(task, context):
        seed = len(demos)
        program, row = teach_placement(robot, memory, task, context, goal(task, context), seed)
        row.update(seed=seed, task=task, context=context)
        demos.append(row)
        if row.get("learning") != "grew":
            raise RuntimeError(f"teaching failed: {row}")
        return program

    def evaluate(phase, task, context, program):
        for initial in scenes:
            robot.reset(**initial)
            ok, message = panda.execute(robot, program)
            row = score(robot, goal(task, context))
            row.update(phase=phase, task=task, context=context, seed=initial["seed"], execution=message,
                       success=bool(ok and row["success"]))
            trials.append(row)

    try:
        demonstrate("A", {})
        evaluate("one_shot", "A", {}, recall(memory, "A", {}))
        examples = {dial: demonstrate("B", {"dial": dial}) for dial in TRAIN}
        extended = demonstrate("B", {"dial": 0., "lane": .5})
        path = output / "memory.json"
        memory.save(path)
        memory = TaskMemory.load(path)
        report["memory"] = memory.summary()
        for dial in HELD_OUT:
            context = {"dial": dial}
            evaluate("two_shot", "B", context, recall(memory, "B", context))
            nearest = min(examples, key=lambda x: abs(dial - x))
            evaluate("nearest", "B", context, examples[nearest])
            context = {"dial": dial, "lane": .5}
            evaluate("new_variable", "B", context, recall(memory, "B", context))
            evaluate("new_variable_replay", "B", context, extended)
        evaluate("return_after_reload", "A", {}, recall(memory, "A", {}))
        summary = {}
        for phase in dict.fromkeys(row["phase"] for row in trials):
            rows = [row for row in trials if row["phase"] == phase]
            summary[phase] = dict(successes=sum(row["success"] for row in rows), count=len(rows),
                                  mean_error_mm=float(np.mean([row["error_mm"] for row in rows])))
        report["summary"] = summary
        report["same_return_xy"] = all(
            before["actual_xy_m"] == after["actual_xy_m"]
            for before, after in zip(trials[:len(scenes)], trials[-len(scenes):]))
        return summary
    finally:
        report["source_changed_during_run"] = report["sources"] != sources()
        (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[73210, 73211])
    args = parser.parse_args()
    if min(args.seeds) < 4 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct relocation seeds >= 4; seeds 0 through 3 are used for teaching")
    print(json.dumps(run(args.output, args.seeds), indent=2))


if __name__ == "__main__":
    main()
