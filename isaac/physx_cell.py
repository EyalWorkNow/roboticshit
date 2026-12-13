"""NVIDIA ovphysx, fixed G1 elbow. Read state, write only angular drive targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mujoco'))
from usk_task_memory import TaskMemory

BASE_Z = .75824278
GOAL = 60.
TEMPLATE = Template((HERE / 'press_cell.usda.in').read_text())


def station(part):
    mass, travel, stiffness = part
    return TEMPLATE.substitute(center=BASE_Z + .052 + travel/1000, mass=mass, stiffness=stiffness)


class Cell:
    def __init__(self, path):
        from ovphysx import PhysX
        from ovphysx.types import SimObjectType
        from ovphysx.samples.python_samples.session_write import attach_scene
        self.types = SimObjectType
        PhysX.set_cpu_mode(True)
        self.p = PhysX()
        self.stage = attach_scene(self.p, path)
        self.p.warmup()
        self.p.wait_all()
        self.trace = []

    def close(self):
        self.p.wait_task(self.p.detach_ovstage())
        self.p.destroy()
        self.stage.destroy()

    def sample(self, command):
        with self.p.write_sync(self.types.ARTICULATION_JOINT, ['jointPositionTarget'],
                               pattern='/World/G1/Elbow') as session:
            group = session.groups[0]
            group.tensors[0].assign([float(command)])
            session.commit_sync(group)
        for _ in range(5):
            self.p.step_sync(.002)
        with self.p.read_sync(self.types.ARTICULATION_JOINT, ['jointPosition'],
                              pattern='/World/G1/Elbow') as state:
            angle = float(state.groups[0].tensors[0].numpy().item())
        with self.p.read_sync(self.types.RIGID_BODY, ['position'], pattern='/World/Cap') as state:
            z = float(state.groups[0].tensors[0].numpy().reshape(-1)[2])
        height = (z + .008 - BASE_Z) * 1000
        self.trace.append([angle, height, float(command)])
        return height


# mass (kg), nominal excess height (mm), effective stiffness (N/m).
DEMO = [(.25, 14, 850), (.45, 33, 1750), (.38, 23, 1300)]
CHALLENGE = (.85, 38, 2400)
TASK = 'seal_dwell'
TOL = 1.5
PROBE = 120
RELEASE = 260
DWELL = 30
LENGTH = 350


def test_parts():
    rng = np.random.default_rng(114231)
    return [(round(rng.uniform(.2, .7), 3), int(rng.integers(16, 33)),
             int(rng.integers(900, 1701))) for _ in range(12)]


def context(measured):
    return {'probe': (measured - GOAL) / 10.}


def decide(mode, measured, memory, examples):
    if mode == 'rbf':
        layers = []
        recall = memory.predict(TASK, context(measured), trace=layers)
        if recall.value is None:
            return None, recall.reason, layers
        return float(recall.value[0]), recall.reason, layers
    probes, commands = np.asarray(examples).T
    if mode == 'fixed':
        return float(commands.mean()), mode, []
    if mode == 'linear':
        return float(np.polyval(np.polyfit(probes, commands, 1), measured)), mode, []
    raise ValueError(mode)


def score(trace):
    a = np.asarray(trace)
    if a.shape != (LENGTH, 3) or not np.isfinite(a).all():
        raise ValueError('invalid recording')
    window = a[RELEASE-DWELL:RELEASE, 1]
    error = float(np.max(abs(window-GOAL)))
    rebound = float(abs(a[-1, 1]-a[29, 1]))
    passed = error <= TOL and rebound < .5 and a[-1, 0] < -10
    return dict(passed=bool(passed), max_error_mm=error, rebound_error_mm=rebound)


def cycle(cell, mode, memory, examples):
    for cmd in np.r_[np.full(30, -13.), np.linspace(-13, 0, 55), np.zeros(35)]:
        h = cell.sample(cmd)
    probe = h
    if mode == 'teacher':
        for _ in range(105):
            cmd = float(np.clip(cmd + .025*(h-GOAL), -3., 8.))
            h = cell.sample(cmd)
        for _ in range(RELEASE-PROBE-105):
            cell.sample(cmd)
        reason, layers = 'feedback', []
    else:
        cmd, reason, layers = decide(mode, probe, memory, examples)
        if cmd is None:
            # An abstention retracts immediately. No press command is issued.
            cell.sample(-13.)
        else:
            if not -3. <= cmd <= 8.:
                raise ValueError('drive outside experiment range')
            for v in np.r_[np.linspace(0, cmd, 45), np.full(RELEASE-PROBE-45, cmd)]:
                cell.sample(v)
    for v in np.linspace(cell.trace[-1][2], -13, 45):
        cell.sample(v)
    while len(cell.trace) < LENGTH:
        cell.sample(-13.)
    result = dict(mode=mode, probe_mm=probe, command_deg=cmd, reason=reason, layers=layers,
                  trace=cell.trace)
    if cmd is not None:
        result.update(score(cell.trace))
    return result


def episode(job):
    part, mode, memory, examples = job
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'cell.usda'
        path.write_text(station(part))
        cell = Cell(path)
        try:
            return dict(part=part, **cycle(cell, mode, memory, examples))
        finally:
            cell.close()


def benchmark(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    memory = TaskMemory()
    examples = []
    # Isolate the native runtime. Reinitializing ovphysx in the same process
    # can abort on the second stage attachment in the ARM64 build.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                             max_tasks_per_child=1) as pool:
        demos = list(pool.map(episode, [(p, 'teacher', None, None) for p in DEMO]))
        for d in demos:
            if not d['passed']:
                raise RuntimeError('failed demonstration')
            examples.append((d['probe_mm'], d['command_deg']))
            memory.observe(TASK, context(d['probe_mm']), [d['command_deg']])
        memory.save(out/'memory.json')
        frozen = TaskMemory.load(out/'memory.json')
        print('teacher', examples, flush=True)
        jobs = [(p, m, frozen, examples) for p in test_parts() for m in ('fixed', 'linear', 'rbf')]
        trials = []
        for row in pool.map(episode, jobs + [(CHALLENGE, 'rbf', frozen, examples)]):
            trials.append(row)
            print(row['part'], row['mode'], row.get('max_error_mm'), row['reason'], flush=True)
    challenge = trials.pop()
    report = dict(engine='NVIDIA ovphysx', version=version('ovphysx'), device='CPU',
                  dt_s=.002, substeps=5, columns=['elbow_deg', 'cap_mm', 'target_deg'],
                  goal_mm=GOAL, tolerance_mm=TOL, dwell=[RELEASE-DWELL, RELEASE],
                  demos=demos, trials=trials, challenge=challenge)
    (out/'trace.json').write_text(json.dumps(report, allow_nan=False)+'\n')
    (out/'press.usda').write_text(station(test_parts()[0]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    benchmark(args.output, args.workers)
