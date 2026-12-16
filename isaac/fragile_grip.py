"""G1 transfer experiment. SI physics, UI inputs in grams, mm and centinewtons."""
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np

from laminate import ROOT, TaskMemory

# Mass, width, surface friction x 100, sustained damage limit per jaw x 100.
PRESETS = [(80, 36, 85, 105), (240, 56, 65, 285), (450, 74, 55, 565)]
BOUNDS = [(60, 500), (32, 78), (50, 90), (45, 680)]
MEMORY = ROOT / "build/grip_lab/memory.json"
FIXED = 1.8
TASK = "grip"
TRAVEL = .195
RAISE = .085
HALF = .032
DT = .001
SUBSTEPS = 10
DAMAGE_MS = 20
FORCE_UNIT = .05


def validate(part):
    if (not isinstance(part, (tuple, list)) or len(part) != len(BOUNDS)
            or not all(type(v) is int and lo <= v <= hi for v, (lo, hi) in zip(part, BOUNDS))):
        raise ValueError("Product outside the control range")
    return tuple(part)


def scene(part):
    grams, width, friction, _ = validate(part)
    pads = "".join(f"""
        <body name="pad{s}" gravcomp="1" pos="0 {s*(width/2000 + .012)} 0">
          <joint type="slide" axis="0 {-s} 0" damping="5"/>
          <geom name="tip{s}" size=".02 .006 .019" mass=".022"/>
        </body>""" for s in (-1, 1))
    xml = f"""<mujoco>
      <option timestep="{DT}" cone="elliptic" impratio="20" integrator="implicitfast"/>
      <default>
        <geom solref=".004 1" solimp=".98 .995 .001" friction="{friction/100} .003 .0002"
              type="box" condim="4"/>
      </default>
      <worldbody>
        <geom name="deck" pos="0 0 -.01" size=".22 .35 .01"/>
        <body name="tool" gravcomp="1" pos="0 0 {HALF}">
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="100" diaginertia="1 1 1"/>
          {pads}
        </body>
        <body name="item" pos="0 0 {HALF}">
          <freejoint/>
          <geom name="box" size=".023 {width/2000} {HALF}" mass="{grams/1000}"/>
        </body>
      </worldbody>
    </mujoco>"""
    return mj.MjModel.from_xml_string(xml)


def context(scale_n, width_mm, traction):
    # Quantize the initial load-cell measurement to grams and the gauge to mm.
    return dict(load=round(scale_n / .00981) / 50, width=round(width_mm) / 8, traction=round(traction*100) / 10)


class Trial:
    """One continuous grasp. No reset, attachment or pose writes to the product."""
    def __init__(self, part, mode, memory, fixed=FIXED):
        self.part = validate(part)
        self.mode = mode
        self.memory = memory
        self.fixed = fixed
        self.model = scene(part)
        self.data = mj.MjData(self.model)
        self.data.qpos[1] = RAISE
        self.item = self.model.geom("box").id
        self.pads = {self.model.geom(f"tip{s}").id: i for i, s in enumerate((-1, 1))}
        self.deck = self.model.geom("deck").id
        self.limit = part[3] / 100
        self.over = self.tick = 0
        self.done = False
        self.row = dict(part=self.part, mode=mode, fixed=fixed, phase="Ready", result=None, target=None,
                        peak=0., lift=0., force=0., probe_ms=0, damage=False, trace=[],
                        activation=[], before=memory.summary()["units"])
        self.motion = self.sequence()

    def pose(self):
        return dict(q=self.data.qpos.tolist(), part=self.part, damage=self.row["damage"])

    def move(self, y, z, command):
        """Advance 10 ms. Only the carriage trajectory and two jaw forces are driven."""
        d, m, row = self.data, self.model, self.row
        vector = np.empty(6)
        self.readings = []
        for remaining in range(SUBSTEPS, 0, -1):
            d.qvel[0] = (y - d.qpos[0]) / (DT * remaining)
            d.qvel[1] = (z - d.qpos[1]) / (DT * remaining)
            d.qfrc_applied[2:4] = command
            mj.mj_step(m, d)
            pad = [0., 0.]
            load = shear = 0.
            for i, contact in enumerate(d.contact):
                a, b = contact.geom
                if self.item not in (a, b):
                    continue
                other = a if b == self.item else b
                mj.mj_contactForce(m, d, i, vector)
                if other == self.deck:
                    load += float(vector[0])
                elif other in self.pads:
                    pad[self.pads[other]] += float(vector[0])
                    shear += float(np.hypot(vector[1], vector[2]))
            force = max(pad)
            if force > .05:
                self.readings.append(shear / sum(pad))
            row["peak"] = max(row["peak"], force)
            self.over = self.over + 1 if force > self.limit else 0
            if self.over >= DAMAGE_MS:
                row["damage"] = True
        if not np.isfinite(d.qpos).all():
            raise RuntimeError("Invalid contact state")
        self.tick += 1
        self.scale = load
        self.height = float(d.qpos[6] - HALF)
        row["lift"] = max(row["lift"], self.height * 1000)
        row["force"] = force
        row["trace"].append([self.tick * 10, command, *pad, self.height * 1000, float(d.qpos[5] * 1000)])

    def segment(self, phase, length, y, z, command, start=None):
        self.row["phase"] = phase
        y0, z0 = map(float, self.data.qpos[:2])
        for i in range(1, length + 1):
            u = i / length
            k = u * u * (3 - 2 * u)
            self.move(y0 + (y-y0)*k, z0 + (z-z0)*k,
                      command if start is None else start + (command-start)*k)
            yield

    def accepts(self, features):
        """An optional supervisor can veto the grip after the common sensing stroke."""
        return True

    def sequence(self):
        row = self.row
        yield from self.segment("Approach", 45, 0., 0., 0.)
        width = float(self.model.geom_size[self.item, 1] * 2000)
        load = self.scale
        yield from self.segment("Close jaws", 24, 0., 0., .18)
        # A fixed low-force 0.5 mm stroke gives a tangential / normal force ratio.
        # It is identical for all policies, including recall.
        row["phase"] = "Sense surface"
        readings = []
        for j in range(1, 6):
            self.move(0., j*.0001, .18)
            readings.extend(self.readings)
            yield
        if len(readings) < 20:
            return "missed"
        features = context(load, width, float(np.median(readings)))
        row.update(context=features, scale_n=load)
        if not self.accepts(features):
            row["refusal"] = "previous_damage"
            yield from self.segment("Release", 15, 0., .0005, -.2)
            yield from self.segment("Retract", 30, 0., RAISE, 0.)
            return "blocked"
        if self.mode == "recall":
            answer = self.memory.predict(TASK, features, trace=row["activation"])
            if answer.value is None:
                row["refusal"] = answer.reason
                yield from self.segment("Release", 15, 0., .0005, -.2)
                yield from self.segment("Retract", 30, 0., RAISE, 0.)
                return "unknown"
            target = float(answer.value[0]) * FORCE_UNIT
        elif self.mode == "fixed":
            target = self.fixed
        elif self.mode == "scale":
            target = load * 1.25 / (2 * .65)
        elif self.mode == "friction":
            target = load * 1.25 / (2 * max(.1, features["traction"]/10))
        elif self.mode != "learn":
            raise ValueError("Unknown controller")

        if self.mode == "learn":
            row["phase"] = "Find lift-off"
            for i in range(120):
                force = .18 + .05*i
                self.move(0., .0005 + i*.0001, force)
                row["probe_ms"] += 10
                yield
                if self.height > .0003:
                    target = force * 1.15
                    break
            else:
                return "slipped"
            start = force
        else:
            start = .18
        row["target"] = target
        yield from self.segment("Set grip", 12, 0., float(self.data.qpos[1]), target, start)
        yield from self.segment("Lift", 55, 0., RAISE, target)
        if self.height < .065:
            return "slipped"
        yield from self.segment("Transfer", 80, TRAVEL, RAISE, target)
        if self.height < .06:
            return "slipped"
        seat = max(.002, RAISE - self.height + .001)
        yield from self.segment("Lower", 55, TRAVEL, seat, target)
        yield from self.segment("Release", 20, TRAVEL, seat, -.2)
        yield from self.segment("Inspect", 40, TRAVEL, RAISE, 0.)
        pos = self.data.qpos[4:7]
        row["error_mm"] = float(np.linalg.norm(pos - [0, TRAVEL, HALF]) * 1000)
        settled = np.linalg.norm(self.data.qvel[4:]) < .01 and abs(self.data.qpos[7]) > .995
        if not settled or row["error_mm"] > 3 or row["force"] > .01:
            return "missed"
        if self.mode == "learn":
            row["update"] = self.memory.observe(TASK, features, [target / FORCE_UNIT])
        return "intact"

    def step(self):
        if self.done:
            return
        try:
            next(self.motion)
            if not self.row["damage"]:
                return
            result = "damaged"
        except StopIteration as end:
            result = end.value
        self.done = True
        self.row.update(result=result, after=self.memory.summary()["units"], duration_ms=self.tick*10)


def compact(row):
    return {key: value for key, value in row.items() if key not in ("trace", "activation")}


class Session:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.memory = TaskMemory.load(self.path) if self.path and self.path.exists() else TaskMemory()
        self.rows = []
        self.queue = deque()
        self.running = False
        self.trial = Trial(PRESETS[0], "learn", self.memory)

    def schedule(self, part, modes, fixed=FIXED):
        self.queue.extend((part, mode, fixed) for mode in modes)

    def start(self, action, part):
        if self.running:
            raise ValueError("Please wait for the current transfer")
        if action == "reset":
            if self.path:
                TaskMemory().save(self.path)
            self.__init__(self.path)
            return
        if action == "guide":
            if self.memory.summary()["units"]:
                raise ValueError("Start the guided experiment with empty memory")
            for product in (PRESETS[0], PRESETS[2]):
                self.schedule(product, ["fixed", "learn"])
            for product in (PRESETS[0], PRESETS[2]):
                self.schedule(product, ["recall"])
        else:
            if not isinstance(part, list) or len(part) != 5:
                raise ValueError("Expected product and fixed force")
            product = validate(part[:4])
            if type(part[4]) is not int or not 20 <= part[4] <= 650:
                raise ValueError("Invalid force")
            modes = {"learn": ["learn", "recall"], "fixed": ["fixed"], "recall": ["recall"],
                     "compare": ["fixed", "recall"]}
            if not isinstance(action, str) or action not in modes:
                raise ValueError("Unknown action")
            self.schedule(product, modes[action], part[4]/100)
        self.advance()
        self.running = True

    def advance(self):
        part, mode, fixed = self.queue.popleft()
        self.trial = Trial(part, mode, self.memory, fixed)

    def step(self):
        if not self.running:
            return
        if self.trial.done:
            self.advance()
        self.trial.step()
        if self.trial.done:
            row = self.trial.row
            self.rows.append(row)
            if row.get("update") and self.path:
                self.memory.save(self.path)
            if row["mode"] == "learn" and row.get("update") not in ("grew", "updated", "relearned"):
                self.queue.clear()
            self.running = bool(self.queue)

    def snapshot(self, full=False):
        r = self.trial.row
        return dict(engine="MuJoCo " + mj.__version__, tick=self.trial.tick, force_unit=FORCE_UNIT,
                    running=self.running, presets=PRESETS, bounds=BOUNDS, pose=self.trial.pose(),
                    current=compact(r), series=[[v[0], max(v[2:4])] for v in r["trace"]],
                    memory=self.memory.to_dict(), remaining=len(self.queue),
                    rows=self.rows if full else [compact(row) for row in self.rows[-8:]],
                    count=len(self.rows))
