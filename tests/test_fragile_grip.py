import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "isaac"))
sys.path.insert(0, str(ROOT / "tools"))

from fragile_grip import PRESETS, Session, TaskMemory, validate
from benchmark_fragile_grip import run


class GripTests(unittest.TestCase):
    def finish(self, session):
        for _ in range(3500):
            session.step()
            if not session.running:
                return session.rows
        self.fail("Trial did not finish")

    def test_guide(self):
        s = Session()
        s.start("guide", None)
        with self.assertRaises(ValueError):
            s.start("reset", None)
        rows = self.finish(s)
        self.assertEqual([r["result"] for r in rows],
                         ["damaged", "intact", "slipped", "intact", "intact", "intact"])
        self.assertEqual([r["after"] for r in rows], [0, 1, 1, 2, 2, 2])
        for i, j in ((1, 4), (3, 5)):
            first, again = rows[i], rows[j]
            self.assertEqual(first["part"], again["part"])
            self.assertAlmostEqual(first["target"], again["target"])
            self.assertGreater(first["probe_ms"], 0)
            self.assertEqual(again["probe_ms"], 0)
            self.assertAlmostEqual(first["duration_ms"] - again["duration_ms"], first["probe_ms"])
            self.assertEqual(len(again["activation"]), 1)
            self.assertLess(again["error_mm"], 3.)
            self.assertGreater(again["lift"], 65)
            self.assertEqual(again["force"], 0)
            self.assertEqual([t[0] for t in first["trace"]], list(range(10, first["duration_ms"]+1, 10)))
        json.dumps(s.snapshot(full=True), allow_nan=False)

    def test_persistence_and_empty_control(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grip.json"
            s = Session(path)
            package = [*PRESETS[1], 180]
            s.start("recall", package)
            self.assertEqual(self.finish(s)[-1]["result"], "unknown")
            self.assertFalse(path.exists())
            s.start("learn", package)
            self.finish(s)
            stored = path.read_bytes()
            s = Session(path)
            s.start("recall", package)
            self.assertEqual(self.finish(s)[-1]["result"], "intact")
            self.assertEqual(path.read_bytes(), stored)
            s.start("reset", None)
            self.assertFalse(Session(path).memory.to_dict()["units"])

    def test_same_geometry_different_surface(self):
        m = TaskMemory()
        a, b = (300, 54, 85, 440), (300, 54, 50, 440)
        first = run(a, "learn", m)
        self.assertEqual(first["result"], "intact")
        self.assertEqual(run(b, "recall", m)["result"], "unknown")
        second = run(b, "learn", m)
        self.assertEqual(second["result"], "intact")
        self.assertGreater(second["target"], first["target"])
        self.assertEqual(m.summary()["units"], 2)
        self.assertAlmostEqual(run(a, "recall", m)["target"], first["target"])
        self.assertAlmostEqual(run(b, "recall", m)["target"], second["target"])

    def test_unobservable_damage_limit_and_failed_learning(self):
        m = TaskMemory()
        run((300, 54, 85, 440), "learn", m)
        before = m.to_dict()
        r = run((300, 54, 85, 155), "recall", m)
        self.assertEqual(r["result"], "damaged")
        self.assertEqual(run((450, 66, 50, 110), "learn", m)["result"], "damaged")
        self.assertEqual(before, m.to_dict())

    def test_invalid_inputs(self):
        for part in [None, (0, 30, 90, 500), (80, 36, 85), (80, 36, True, 100)]:
            with self.assertRaises(ValueError):
                validate(part)
        s = Session()
        with self.assertRaises(ValueError):
            s.start("fixed", [*PRESETS[0], 999])
        self.assertFalse(s.running)
