"""Behavioral checks for growing task responses and simulated Panda contacts."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "mujoco"))
from usk_growing_memory import _digest
from usk_oneshot_panda import OneShotProgram
from usk_panda_task import recall, task_key, teach
from usk_task_memory import TaskMemory
import panda_task


class TaskMemoryTests(unittest.TestCase):
    def setUp(self):
        self.m = TaskMemory()

    def test_one_shot_recall_and_new_task_are_isolated(self):
        self.assertEqual(self.m.predict("A", {}).reason, "unknown_task")
        y = np.array([2., -3.])
        self.assertEqual(self.m.observe("A", {}, y), "grew")
        y[:] = 0
        self.m.observe("B", {}, [5])
        self.m.predict("A", {}).value[:] = 6
        np.testing.assert_array_equal(self.m.predict("A", {}).value, [2, -3])
        self.assertEqual(self.m.summary()["tasks"], 2)
        self.assertEqual(self.m.predict("B", {"extra": 0}).reason, "unknown_variables")

    def test_interpolates_between_examples_without_updating(self):
        for x in (-.8, .8):
            self.m.observe("turn", {"x": x}, [4*x, 1])
        before = self.m.to_dict()
        trace = []
        result = self.m.predict("turn", {"x": .4}, trace=trace)
        self.assertLess(abs(result.value[0] - 1.6), .2)
        self.assertAlmostEqual(result.value[1], 1)
        np.testing.assert_allclose(np.array(trace[0]["activation"]) @ trace[0]["output_weights"],
                                   result.value)
        self.assertEqual(before, self.m.to_dict())

    def test_close_anchors_survive_continued_expansion(self):
        for i in range(36):
            self.m.observe("curve", {"x": .05*i}, [np.sin(i)])
        self.assertEqual(self.m.summary()["units"], 36)
        for i in range(36):
            value = self.m.predict("curve", {"x": .05*i}).value
            np.testing.assert_allclose(value, [np.sin(i)], atol=1e-9)

    def test_transfer_adds_only_the_missing_residual_and_chains(self):
        for x in (-.8, .8):
            self.m.observe("place", {"x": x}, [x, 0])
        self.m.observe("place", {"x": 0, "y": .2}, [0, 5])
        self.m.observe("place", {"z": 0, "x": 0, "y": .2}, [0, 8])
        trace = []
        r = self.m.predict("place", {"x": .8, "y": .2, "z": 0}, trace=trace)
        self.assertTrue(r.transferred)
        np.testing.assert_allclose(r.value, [.8, 8])
        self.assertEqual(len(trace), 3)
        self.assertEqual(self.m.summary()["transfer_links"], 2)
        # Refit a parent. Both extended demonstrations must stay fixed.
        self.m.observe("place", {"x": .8}, [1.2, .8])
        for context, expected in (({"x": 0, "y": .2}, [0, 5]),
                                  ({"x": 0, "y": .2, "z": 0}, [0, 8])):
            np.testing.assert_allclose(self.m.predict("place", context).value, expected, atol=1e-12)
        self.assertIsNone(self.m.predict("place", {"x": 0, "y": .8}).value)

    def test_neither_missing_nor_ambiguous_features_authorize_reuse(self):
        self.m.observe("A", {"x": 0, "y": 0}, [4])
        self.assertIsNone(self.m.predict("A", {"x": 0}).value)
        for var in ("x", "y"):
            for v in (-.8, .8):
                self.m.observe("A", {var: v}, [v])
        self.assertEqual(self.m.summary()["transfer_links"], 0)
        self.assertIsNone(self.m.predict("A", {"x": .4, "y": 0}).value)
        np.testing.assert_array_equal(self.m.predict("A", {"x": 0, "y": 0}).value, [4])

    def test_coverage_and_amplification_gates(self):
        self.m.observe("A", {"x": 0}, [1])
        self.assertEqual(self.m.predict("A", {"x": 2}).reason, "outside_radius")
        self.assertEqual(self.m.predict("A", {"x": .3}).reason, "unsupported_variables")
        self.m.observe("A", {"x": .2}, [4])
        self.assertEqual(self.m.predict("A", {"x": -.2}).reason, "unstable_interpolation")

    def test_repeated_demonstration_updates_without_growth_and_conflict_blocks(self):
        self.m.observe("A", {"x": 0}, [2])
        self.assertEqual(self.m.observe("A", {"x": .01}, [2.4]), "updated")
        self.assertAlmostEqual(self.m.predict("A", {"x": 0}).value[0], 2.2)
        self.m.observe("A", {"x": 1}, [-1])
        self.assertEqual(self.m.observe("A", {"x": 0}, [8]), "conflict")
        for x in (0, .5):
            self.assertEqual(self.m.predict("A", {"x": x}).reason, "conflicting_demonstrations")
        self.assertAlmostEqual(self.m.predict("A", {"x": 1}).value[0], -1)
        self.assertEqual(self.m.observe("A", {"x": 0}, [8.2]), "relearned")
        self.assertAlmostEqual(self.m.predict("A", {"x": 0}).value[0], 8.1)
        self.assertEqual(self.m.summary()["units"], 2)

    def test_invalid_inputs_and_full_budget_leave_old_knowledge_in_place(self):
        m = TaskMemory(1)
        m.observe("A", {}, [3])
        before = m.to_dict()
        self.assertEqual(m.observe("B", {}, [1]), "capacity_refused")
        for task, c, y in (("", {}, [3]), ("A", {"x": True}, [1]), ("A", {}, [1, 2]),
                           ("B", {}, [1, False]), ("A", {"x": np.inf}, [1]),
                           ("A", {"x": "1"}, [1]), ("A", {}, [np.nan]), ("A", {}, [])):
            with self.subTest(c=c, y=y), self.assertRaises(ValueError):
                m.observe(task, c, y)
        self.assertEqual(m.to_dict(), before)
        self.assertEqual(m.observe("A", {}, [3]), "updated")

    def test_persistence_refits_weights_keeps_conflicts_and_rejects_corruption(self):
        for x in (-.8, .8):
            self.m.observe("A", {"x": x}, [x])
        self.m.observe("A", {"x": 0, "y": 1}, [4])
        self.m.observe("B", {}, [0])
        self.m.observe("B", {}, [4])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "nested/memory.json"
            self.m.save(path)
            restored = TaskMemory.load(path)
            self.assertEqual(restored.to_dict(), self.m.to_dict())
            self.assertIsNone(restored.predict("B", {}).value)
            q = {"x": -.4, "y": 1}
            np.testing.assert_array_equal(restored.predict("A", q).value, self.m.predict("A", q).value)
            doc = json.loads(path.read_text())
            doc["payload"]["units"][0]["samples"] = -1
            for rehash in (False, True):
                if rehash:
                    doc["sha256"] = _digest(doc["payload"])
                path.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    TaskMemory.load(path)
            path.write_text('{"units": [], "units": []}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                TaskMemory.load(path)


class PandaTaskTests(unittest.TestCase):
    def program(self, yaw=0., release=.02):
        p = OneShotProgram()
        p.learn({"grasp": (np.array([.2, .1, .033]), yaw, np.array([.2, .1, 0.])),
                 "release": (np.array([.4 + release, .3, .105]), yaw, np.array([.4, .3, 0.]))})
        return p

    def test_contact_offsets_rotate_with_the_new_platform(self):
        m = TaskMemory()
        teach(m, "place", {}, self.program())
        p = recall(m, "place", {})
        xy, yaw = p.from_frame(np.array([.5, -.3, math.pi/2]), p.release_off)
        np.testing.assert_allclose(xy, [.5, -.28])
        self.assertAlmostEqual(yaw, math.pi/2)
        with self.assertRaisesRegex(ValueError, "unknown_variables"):
            recall(m, "place", {"lane": 0})

    def test_angles_wrap_and_opposite_grasps_abstain(self):
        m = TaskMemory()
        for x in (-.8, .8):
            teach(m, "turn", {"x": x}, self.program(math.copysign(math.pi-.01, x)))
            teach(m, "opposite", {"x": x}, self.program(0 if x < 0 else math.pi))
        p = recall(m, "turn", {"x": 0})
        self.assertAlmostEqual(abs(p.release_off[2]), math.pi)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            recall(m, "opposite", {"x": 0})

    def test_bounds_apply_at_teaching_and_after_retrieval(self):
        m = TaskMemory()
        with self.assertRaisesRegex(ValueError, "envelope"):
            teach(m, "turn", {}, self.program(release=.08))
        self.assertEqual(m.summary()["units"], 0)
        m.observe(task_key("turn"), {}, [0, 0, 3, 8, 0, 9, 0, 10, 8, 0])
        with self.assertRaisesRegex(ValueError, "envelope"):
            recall(m, "turn", {})

    def test_failed_placement_does_not_become_a_demonstration(self):
        m = TaskMemory()
        with patch.object(panda_task.panda, "_demonstrate_at", return_value=self.program()), \
                patch.object(panda_task, "score", return_value={"success": False}):
            panda_task.teach_placement(unittest.mock.Mock(), m, "turn", {}, [0., 0.], 1)
        self.assertEqual(m.summary()["units"], 0)


if __name__ == "__main__":
    unittest.main()
