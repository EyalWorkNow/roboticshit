"""Online G1 press experiment. A tick advances 10 ms of simulated time."""
from collections import deque

import mujoco as mj
import numpy as np

from g1_factory import HEIGHT, ROOT, TaskMemory, reduced_g1, scene

ASSET = ROOT / "mujoco/mujoco_menagerie/unitree_g1/g1.xml"
GOAL = HEIGHT * 1000
TOLERANCE = .5
TICKS = 250
PROBE = 100
FIXED_MRAD = 13.
TASK = "press_after_probe"
# Grams, mm, N/m. Only the experiment harness sees these parameters.
PRESETS = [(200, 30, 520), (700, 10, 240), (390, 20, 420)]
BOUNDS = [(200, 700), (10, 30), (240, 520)]


def validate(part):
    if (not isinstance(part, (tuple, list)) or len(part) != len(BOUNDS)
            or not all(type(v) is int and lo <= v <= hi for v, (lo, hi) in zip(part, BOUNDS))):
        raise ValueError("Part outside the control range")
    return tuple(part)


def context(probe_mm):
    return {"probe": (probe_mm - GOAL - 4.) / 2.45}


class Trial:
    def __init__(self, xml, part, mode, memory, *, linear=None):
        if mode not in ("fixed", "teach", "recall", "linear") or (mode == "linear") != callable(linear):
            raise ValueError("Invalid controller")
        self.linear = linear
        mass, travel, stiffness = validate(part)
        self.model, self.data = scene(xml, (mass / 1000, travel, stiffness))
        # The fixture datum is independent of the cap and its travel.
        base = next(i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == 0)
        self.datum = float(self.data.geom_xpos[base, 2] + self.model.geom_size[base, 2])
        self.memory = memory
        self.row = dict(part=part, mode=mode, before=memory.summary()["units"],
                        probe_mm=None, command_mrad=None, reason=None, weights=[], trace=[])
        self.command = -2.
        self.mode = mode
        self.tick = 0

    def height(self):
        return float((self.data.geom("lid").xpos[2] + .008 - self.datum) * 1000)

    def pose(self):
        return float(self.data.qpos[0]), self.height()

    def step(self):
        i, row = self.tick, self.row
        if i == PROBE:
            row["probe_mm"] = self.height()
            if self.mode == "fixed":
                self.command = FIXED_MRAD
            elif self.mode == "linear":
                self.command = self.linear(row["probe_mm"])
            elif self.mode == "recall":
                prediction = self.memory.predict(TASK, context(row["probe_mm"]), trace=row["weights"])
                if prediction.value is None:
                    row["reason"] = prediction.reason
                else:
                    self.command = float(prediction.value[0])
        if PROBE <= i < 190 and self.mode == "teach":
            self.command += .18 * max(0., self.height() - GOAL)
        if i >= PROBE and not row["reason"]:
            row["command_mrad"] = self.command
        fraction = max(0., min(1., i / 75, (230 - i) / 35))
        self.data.ctrl[0] = -.22 + fraction * (self.command / 1000 + .22)
        mj.mj_step(self.model, self.data, nstep=5)
        mj.mj_forward(self.model, self.data)
        angle, height = self.pose()
        if not np.isfinite([angle, height]).all():
            raise RuntimeError("Invalid press state")
        self.tick += 1
        row["trace"].append([self.tick * 10, angle, height, float(self.data.ctrl[0])])
        if self.tick == TICKS:
            error = height - GOAL
            stable = float(np.ptp([p[2] for p in row["trace"][-10:]])) < .2
            passed = abs(error) <= TOLERANCE and stable and angle < -.15
            row.update(error_mm=error, stable=stable, passed=None if row["reason"] else passed)
            if self.mode == "teach" and passed:
                row["update"] = self.memory.observe(TASK, context(row["probe_mm"]), [self.command])
            row["after"] = self.memory.summary()["units"]


class Session:
    def __init__(self):
        self.xml = reduced_g1(ASSET)
        self.reset()

    def reset(self):
        self.memory = TaskMemory()
        self.queue = deque()
        self.rows = []
        self.trial = Trial(self.xml, PRESETS[0], "fixed", self.memory)
        self.running = False

    def start(self, action, part):
        if self.running:
            raise ValueError("A run is already active")
        if action == "reset":
            self.reset()
            return
        if action not in ("guide", "learn", "test"):
            raise ValueError("Unknown action")
        if action == "guide":
            if self.rows:
                raise ValueError("Reset before starting the guided run")
            for index, preset in enumerate(PRESETS):
                self.schedule(preset, index < 2)
        else:
            self.schedule(validate(part), action == "learn")
        self.running = True
        self.advance()

    def schedule(self, part, teach):
        for mode in (("fixed", "teach", "recall") if teach else ("fixed", "recall")):
            self.queue.append((part, mode))

    def advance(self):
        part, mode = self.queue.popleft()
        self.trial = Trial(self.xml, part, mode, self.memory)

    def step(self):
        if not self.running:
            return
        if self.trial.tick == TICKS:
            self.advance()
        self.trial.step()
        if self.trial.tick == TICKS:
            self.rows.append(self.trial.row)
            self.running = bool(self.queue)

    def snapshot(self, full=False):
        def compact(row):
            return {k: v for k, v in row.items() if k not in ("trace", "weights")}
        return dict(engine="MuJoCo " + mj.__version__, goal=GOAL, tolerance=TOLERANCE,
                    tick=self.trial.tick, running=self.running, presets=PRESETS, bounds=BOUNDS,
                    current=compact(self.trial.row), pose=self.trial.pose(), memory=self.memory.to_dict(),
                    rows=self.rows if full else [compact(r) for r in self.rows[-8:]], count=len(self.rows))
