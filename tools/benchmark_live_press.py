"""Two lessons, then a frozen paired comparison on previously unseen inserts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isaac"))
from live_press import BOUNDS, PRESETS, Session, Trial, TICKS


def run(session, part, mode, linear=None):
    trial = Trial(session.xml, part, mode, session.memory, linear=linear)
    for _ in range(TICKS):
        trial.step()
    row = trial.row
    return {k: v for k, v in row.items() if k not in ("trace", "weights")}


def compare(n=100, seed=500):
    session = Session()
    lessons = [run(session, p, "teach") for p in PRESETS[:2]]
    if not all(r["passed"] for r in lessons):
        raise RuntimeError("Calibration failed")
    a, b = lessons
    slope = (a["command_mrad"] - b["command_mrad"]) / (a["probe_mm"] - b["probe_mm"])

    def line(height):
        return a["command_mrad"] + slope * (height - a["probe_mm"])

    frozen = session.memory.to_dict()
    rng = np.random.default_rng(seed)
    modes = ["fixed", "linear", "recall"]
    cases = []
    while len(cases) < n:
        part = tuple(int(rng.integers(lo, hi + 1)) for lo, hi in BOUNDS)
        if part in PRESETS or part in cases:
            continue
        cases.append(part)
    rows = [run(session, part, mode, line if mode == "linear" else None)
            for part in cases for mode in modes]
    if session.memory.to_dict() != frozen:
        raise RuntimeError("Test modified the network")
    scores = {}
    for mode in modes:
        group = [row for row in rows if row["mode"] == mode]
        errors = [abs(row["error_mm"]) for row in group if row["passed"] is not None]
        scores[mode] = dict(passed=sum(bool(row["passed"]) for row in group),
                            abstained=n - len(errors),
                            mean_abs_mm=float(np.mean(errors)) if errors else None)
    return dict(seed=seed, n=n, lessons=lessons, scores=scores, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = compare(seed=args.seed)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["scores"], indent=2))
