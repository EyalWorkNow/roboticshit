from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "isaac"))
sys.path.insert(0, str(ROOT / "tools"))

from live_press import ASSET, PRESETS, Session, TICKS, validate
from benchmark_live_press import compare


class InputTests(unittest.TestCase):
    def test_reject_invalid_parts(self):
        for part in ([0, 1, 2], [700, 10], [200.0, 30, 520], None):
            with self.assertRaises(ValueError):
                validate(part)


@unittest.skipUnless(ASSET.exists(), "Requires Unitree G1 Menagerie assets")
class PressTests(unittest.TestCase):
    def setUp(self):
        self.session = Session()

    def finish(self):
        for _ in range(8 * TICKS):
            self.session.step()
            if not self.session.running:
                return self.session.rows
        self.fail("Did not finish the experiment")

    def test_guided_run(self):
        s = self.session
        s.start("guide", None)
        with self.assertRaises(ValueError):
            s.start("reset", None)
        rows = self.finish()
        self.assertEqual([r["after"] for r in rows], [0, 1, 1, 1, 2, 2, 2, 2])
        for index in [0, 3]:
            fixed, teacher, recalled = rows[index:index + 3]
            self.assertFalse(fixed["passed"])
            self.assertTrue(teacher["passed"] and recalled["passed"])
            self.assertEqual(fixed["probe_mm"], recalled["probe_mm"])
            self.assertAlmostEqual(teacher["command_mrad"], recalled["command_mrad"])
        self.assertGreater(rows[0]["error_mm"], .5)
        self.assertLess(rows[3]["error_mm"], -.5)
        self.assertTrue(rows[-1]["passed"])
        self.assertEqual(rows[-1]["part"], PRESETS[2])
        self.assertEqual(len(rows[-1]["weights"][0]["centers"]), 2)
        for r in rows:
            self.assertEqual(len(r["trace"]), TICKS)
            self.assertAlmostEqual(r["error_mm"], r["trace"][-1][2] - 60)

    def test_frozen_and_reset(self):
        s = self.session
        s.start("test", PRESETS[0])
        self.assertEqual(self.finish()[-1]["reason"], "unknown_task")
        s.start("learn", PRESETS[0])
        self.assertTrue(self.finish()[-1]["passed"])
        before = s.memory.to_dict()
        s.start("test", PRESETS[1])
        row = self.finish()[-1]
        self.assertIsNone(row["passed"])
        self.assertIsNone(row["command_mrad"])
        self.assertEqual(before, s.memory.to_dict())
        s.start("reset", None)
        self.assertEqual(s.memory.summary()["units"], 0)
        self.assertEqual(s.rows, [])

    def test_paired_controls(self):
        result = compare(5)
        for i in range(0, len(result["rows"]), 3):
            group = result["rows"][i:i + 3]
            self.assertEqual(len({r["probe_mm"] for r in group}), 1)
            self.assertEqual(len({r["part"] for r in group}), 1)
            self.assertNotIn(group[0]["part"], PRESETS)
            self.assertEqual({r["mode"] for r in group}, {"fixed", "linear", "recall"})
