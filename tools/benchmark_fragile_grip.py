"""Paired, seeded transfers and delayed recall after a disk round trip."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac"))
from fragile_grip import TaskMemory, Trial, compact


def products(seed, count):
    rng = np.random.default_rng(seed)
    for index in range(count):
        grams = int(rng.integers(65, 451))
        width = int(rng.integers(32, 79))
        surface = int(rng.integers(50, 91))
        # Synthetic tolerances relative to static friction demand, set before trials.
        demand = .00981 * grams / (2 * surface / 100)
        limit = round(100 * (rng.uniform(1.35, 1.55) * demand + .24))
        yield grams, width, surface, min(680, limit)


def run(part, mode, memory):
    trial = Trial(part, mode, memory)
    while not trial.done:
        trial.step()
    return compact(trial.row)


def compare(seed=500, count=36):
    parts = list(products(seed, count))
    memory = TaskMemory()
    rows = []
    for part in parts:
        for mode in ("fixed", "scale", "friction", "learn"):
            rows.append(run(part, mode, memory))
    with TemporaryDirectory() as temp:
        path = Path(temp) / "memory.json"
        memory.save(path)
        frozen = TaskMemory.load(path)
    for index in np.random.default_rng(seed + 1).permutation(count):
        rows.append(run(parts[index], "recall", frozen))
    if frozen.to_dict() != memory.to_dict():
        raise RuntimeError("Recall changed the learned state")
    scores = {mode: dict(Counter(r["result"] for r in rows if r["mode"] == mode))
              for mode in ("fixed", "scale", "friction", "learn", "recall")}
    lessons = {r["part"]: r for r in rows if r["mode"] == "learn"}
    recalls = [r for r in rows if r["mode"] == "recall"]
    pairs = [(lessons[r["part"]], r) for r in recalls
             if r["result"] == lessons[r["part"]]["result"] == "intact"]
    same = sum(abs(a["target"] - b["target"]) < 1e-8 for a, b in pairs)
    saved = mean(a["duration_ms"] - b["duration_ms"] for a, b in pairs) if pairs else None
    return dict(seed=seed, count=count, units=frozen.summary()["units"], scores=scores,
                identical_targets=same, mean_saved_ms=saved, rows=rows)


def write_csv(report, path):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["mass_g", "width_mm", "friction", "damage_N", "mode", "target_N",
                         "peak_N", "lift_mm", "probe_ms", "duration_ms", "result", "memory_units"])
        for row in report["rows"]:
            mass, width, friction, limit = row["part"]
            writer.writerow([mass, width, friction/100, limit/100, row["mode"], row["target"],
                             row["peak"], row["lift"], row["probe_ms"], row["duration_ms"],
                             row["result"], row["after"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    report = compare(args.seed)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.csv:
        write_csv(report, args.csv)
    print({k: v for k, v in report.items() if k != "rows"})
