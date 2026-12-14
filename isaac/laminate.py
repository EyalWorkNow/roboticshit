"""Three-sheet laminated vibration pad. SI units, Z up."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'mujoco'))
from usk_task_memory import TaskMemory

TABLE = .785
JIG = (.36, -.105)
OUT = (.275, .022)
PARTS = [
    # label, stock center, dimensions, mass, linear color
    ('Alloy', (.22, -.265), (.100, .076, .010), .205, (.49, .63, .73)),
    ('Rubber', (.35, -.265), (.090, .066, .016), .105, (.025, .045, .055)),
    ('Cork', (.24, -.119), (.096, .072, .013), .022, (.85, .36, .08)),
]
ARM = ROOT/'isaac/g1_arm.npz'
TOOL = np.array([.29977448, -.14863818, .79824278])


class Arm:
    """Seven revolute joints from the Unitree G1 reference pose."""
    def __init__(self):
        spec = np.load(ARM)
        self.origins, self.axes, self.limits = (spec[k] for k in ('origins','axes','limits'))
        self.q = np.zeros(7)

    def forward(self):
        r, p = np.eye(3), np.zeros(3)
        links, origins, axes = [], [], []
        for o, a, q in zip(self.origins, self.axes, self.q):
            origins.append(r@o+p)
            axes.append(r@a)
            rot = Rotation.from_rotvec(a*q).as_matrix()
            p = p+r@(o-rot@o)
            r = r@rot
            links.append((r,p))
        tip = r@TOOL+p
        jac = np.vstack((np.cross(axes, tip-origins).T, np.array(axes).T))
        return tip, links, jac

    def move(self, target):
        for _ in range(70):
            tip, links, jac = self.forward()
            residual = np.r_[target-tip, -Rotation.from_matrix(links[-1][0]).as_rotvec()]
            if np.linalg.norm(residual) < 1e-5:
                return tip, links
            dq = jac.T@np.linalg.solve(jac@jac.T+.00006*np.eye(6),residual)
            self.q = np.clip(self.q+np.clip(dq,-.15,.15), *self.limits.T)
        raise ValueError(f'unreachable pose {target}, residual {residual}')


def learn():
    memory = TaskMemory()
    # Two calibrated gauge readings and their demonstrated tool offsets.
    for mm in (8., 18.):
        memory.observe('stock', {'gauge': (mm-13.)/10}, [mm])
    return memory


def offset(memory, height_mm):
    recall = memory.predict('stock', {'gauge': (height_mm-13.)/10})
    if recall.value is None:
        raise ValueError(recall.reason)
    return float(recall.value[0])/1000


def plan(memory):
    total = 0.
    for name, xy, size, _, _ in PARTS:
        thickness = offset(memory, size[2]*1000)
        yield name, xy, TABLE+thickness, JIG, TABLE+total+thickness
        total += size[2]
    yield 'Finished', JIG, TABLE+total, OUT, TABLE+total


def path(memory, steps=30):
    pos = np.array([.3,-.15,.89])
    for label, src, z, dst, w in plan(memory):
        for phase, end in [('approach',(*src,.89)), ('pick',(*src,z)), ('lift',(*src,.89)),
                           ('carry',(*dst,.89)), ('seat',(*dst,w)), ('clear',(*dst,.89))]:
            for i in range(1,steps+1):
                u = i/steps
                yield label, phase, pos+(end-pos)*u*u*(3-2*u), i==steps
            pos = np.array(end)
