"""Three independent G1 workstations with explicit, one-way knowledge transfer."""
from collections import deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from fragile_grip import BOUNDS, TaskMemory, Trial, compact, validate

SOURCE = (150, 52, 67, 290)
SECOND = (230, 52, 67, 290)
NEW = (190, 52, 67, 290)
FRAGILE = (320, 52, 65, 150)
GUIDE = [
    (1, "recall", SOURCE), (0, "learn", SOURCE), (1, "publish", SOURCE),
    (1, "recall", SOURCE), (0, "learn", SECOND), (2, "publish", NEW),
    (2, "recall", NEW), (0, "learn", FRAGILE), (0, "learn", FRAGILE),
]
SPACING = .78


class Knowledge:
    def __init__(self):
        self.net = TaskMemory()
        self.damage = set()

    @staticmethod
    def key(features):
        return tuple(features[k] for k in ("load", "width", "traction"))

    def summary(self):
        state = {"net": self.net.to_dict(), "damage": sorted(self.damage)}
        fingerprint = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        return dict(units=self.net.summary()["units"], vetoes=len(self.damage), digest=fingerprint,
                    examples=state["net"]["units"], damage=state["damage"])


class SupervisedTrial(Trial):
    def __init__(self, part, mode, knowledge):
        super().__init__(part, mode, knowledge.net)
        self.knowledge = knowledge

    def accepts(self, features):
        return self.knowledge.key(features) not in self.knowledge.damage


class Fleet:
    def __init__(self):
        self.robots = [Knowledge() for _ in range(3)]
        self.queue = deque()
        self.events = []
        self.running = False
        self.robot = 0
        self.speed = 25
        self.trial = SupervisedTrial(SOURCE, "learn", self.robots[0])
        self.phase = "Ready"
        self.tick = self.elapsed = 0
        self.feed = 0

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for i, robot in enumerate(self.robots):
            robot.net.save(folder / f"g1-{i+1}.json")
        (folder / "fleet.json").write_text(json.dumps([r.summary() for r in self.robots], allow_nan=False))

    def restore(self, folder):
        if self.running:
            raise ValueError("Wait for the transfer to finish")
        folder = Path(folder)
        saved = json.loads((folder / "fleet.json").read_text())
        if len(saved) != 3:
            raise ValueError("Incomplete fleet")
        loaded = [Knowledge() for _ in range(3)]
        for i, (robot, row) in enumerate(zip(loaded, saved)):
            robot.net = TaskMemory.load(folder / f"g1-{i+1}.json")
            robot.damage = set(map(tuple, row["damage"]))
            if robot.summary()["digest"] != row["digest"]:
                raise ValueError("Fleet snapshot mismatch")
        self.robots = loaded

    def start(self, action, part=None):
        if self.running:
            raise ValueError("A run is already active")
        if action == "reset":
            self.__init__()
            return
        if action == "guide":
            if self.events or any(r.summary()["units"] or r.damage for r in self.robots):
                raise ValueError("Start the guided experiment with empty memories")
            self.queue.extend(GUIDE)
        else:
            if not isinstance(part, (list, tuple)) or len(part) != 6:
                raise ValueError("Expected four product controls, station and speed")
            item = validate(part[:4])
            robot, speed = part[4:]
            if type(robot) is not int or robot not in range(3) or type(speed) is not int or not 10 <= speed <= 50:
                raise ValueError("Invalid station or conveyor speed")
            if action not in ("publish", "learn", "recall", "fixed", "friction"):
                raise ValueError("Unknown action")
            if (action == "publish" and robot == 0) or (action == "learn" and robot != 0):
                raise ValueError("Only station A can teach or publish")
            self.speed = speed
            self.queue.append((robot, action, item))
        self.running = True
        self.begin()

    def begin(self):
        self.robot, mode, item = self.queue.popleft()
        knowledge = self.robots[self.robot]
        self.before = knowledge.summary()["digest"]
        self.tick = 0
        self.feed = 0
        self.trial = SupervisedTrial(item, mode, knowledge)
        if mode == "publish":
            self.phase = "Copying A to " + "ABC"[self.robot]
        else:
            self.phase = "Feed"
            self.feed = -.15
            self.feed_ticks = round(1500 / self.speed)

    def step(self):
        if not self.running:
            return
        if self.phase == "Complete":
            self.begin()
        self.tick += 1
        trial = self.trial
        if trial.mode == "publish":
            if self.tick < 100:
                return
            self.robots[self.robot] = deepcopy(self.robots[0])
            row = dict(mode="publish", result="copied", source=self.robots[0].summary()["digest"])
        else:
            self.elapsed += 10
            if self.tick <= self.feed_ticks:
                self.feed = -.15 * (1 - self.tick/self.feed_ticks)
                return
            trial.step()
            self.phase = trial.row["phase"]
            if not trial.done:
                return
            row = trial.row
            if row["result"] == "damaged" and trial.mode == "learn" and "context" in row:
                trial.knowledge.damage.add(Knowledge.key(row["context"]))
            row["feed_ms"] = self.feed_ticks * 10
        row.update(station="ABC"[self.robot], prior=self.before,
                   digest=self.robots[self.robot].summary()["digest"])
        self.events.append(row)
        self.phase = "Complete"
        self.running = bool(self.queue)

    def pose(self):
        return dict(**self.trial.pose(), robot=self.robot, feed=self.feed, phase=self.phase,
                    mode=self.trial.mode, result=self.trial.row["result"])

    def snapshot(self, full=False):
        rows = [r for r in self.events if r["mode"] != "publish"]
        return dict(phase=self.phase, tick=self.tick, running=self.running, pose=self.pose(),
                    current=compact(self.trial.row), remaining=len(self.queue), bounds=BOUNDS,
                    speed=self.speed, robots=[r.summary() for r in self.robots],
                    events=self.events if full else [compact(r) for r in self.events[-10:]],
                    seconds=self.elapsed/1000, count=len(self.events),
                    good=sum(r["result"] == "intact" for r in rows),
                    damage=sum(r["result"] == "damaged" for r in rows),
                    blocked=sum(r["result"] == "blocked" for r in rows))

    def frames(self, stride=10):
        while self.running:
            self.step()
            if self.tick % stride == 0 or self.phase == "Complete":
                yield self.pose()


def capture(path):
    fleet = Fleet()
    fleet.start("guide")
    frames = list(fleet.frames())
    report = fleet.snapshot(full=True)
    report["frames"] = frames
    report["spacing"] = SPACING
    Path(path).write_text(json.dumps(report, allow_nan=False))
    return report


if __name__ == "__main__":
    import sys
    report = capture(sys.argv[1])
    print([(e["station"], e["mode"], e["result"], e.get("target")) for e in report["events"]])
