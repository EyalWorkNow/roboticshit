"""Audit the recorded NVIDIA run without requiring the native SDK."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'isaac'))
import physx_cell as cell

RUN = ROOT/'exam/physx'


class PhysXTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((RUN/'trace.json').read_text())
        cls.memory = cell.TaskMemory.load(RUN/'memory.json')

    def test_matched_inputs_and_frozen_commands(self):
        examples = [(d['probe_mm'], d['command_deg']) for d in self.data['demos']]
        trials = self.data['trials']
        self.assertEqual(len(trials), 36)
        self.assertEqual((RUN/'press.usda').read_text(), cell.station(cell.test_parts()[0]))
        for i, part in enumerate(cell.test_parts()):
            self.assertNotIn(part, cell.DEMO)
            for j, mode in enumerate(('fixed','linear','rbf')):
                row = trials[3*i+j]
                self.assertEqual(tuple(row['part']), part)
                self.assertEqual(row['mode'], mode)
                trace = np.array(row['trace'])
                np.testing.assert_allclose(trace[:120], trials[3*i]['trace'][:120], atol=1e-5)
                cmd, _, _ = cell.decide(mode, trace[119,1], self.memory, examples)
                self.assertAlmostEqual(cmd, row['command_deg'])
                np.testing.assert_allclose(trace[165:260,2], cmd)
                for key, value in cell.score(trace).items():
                    self.assertEqual(row[key], value)

    def test_refusal_and_retraction(self):
        row = self.data['challenge']
        self.assertIsNone(row['command_deg'])
        self.assertIsNone(cell.decide('rbf',row['trace'][119][1],self.memory,None)[0])
        self.assertTrue(all(target == -13. for _,_,target in row['trace'][120:]))
        self.assertLess(row['trace'][-1][0], -10)

    def test_single_bad_sample_fails_dwell(self):
        trace = np.array(self.data['demos'][0]['trace'])
        self.assertTrue(cell.score(trace)['passed'])
        trace[230,1] = 62
        self.assertFalse(cell.score(trace)['passed'])
