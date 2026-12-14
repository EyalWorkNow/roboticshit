import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'isaac'))
import laminate as sim


class TestLaminate(unittest.TestCase):
    def test_poses(self):
        arm = sim.Arm()
        marks = []
        for name,phase,target,end in sim.path(sim.learn(),steps=120):
            tip,links = arm.move(target)
            self.assertLess(np.linalg.norm(target-tip),1e-5)
            self.assertLess(np.linalg.norm(links[-1][0]-np.eye(3)),2e-5)
            self.assertTrue(np.all(arm.q>=arm.limits[:,0]))
            self.assertTrue(np.all(arm.q<=arm.limits[:,1]))
            if end and phase=='seat':
                marks.append(tip)
        self.assertEqual(len(marks),4)
        np.testing.assert_allclose(marks[-1],[*sim.OUT,sim.TABLE+.039],atol=.0001)

    def test_offsets(self):
        memory = sim.learn()
        for mm in [10,13,16]:
            self.assertLess(abs(sim.offset(memory,mm)-mm/1000),.0001)
        with self.assertRaises(ValueError):
            sim.offset(memory,50)
