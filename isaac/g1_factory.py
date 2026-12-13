"""Fixed-base G1 press-fit experiment. All distances in SI units."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mujoco"))
from usk_task_memory import TaskMemory


# Cap mass (kg), press travel (mm), effective insert stiffness (N/m).
TEACH = [(.70, 10, 240), (.20, 30, 520)]
TEST = [(.56, 12, 330), (.39, 20, 420), (.26, 29, 490), (.52, 27, 435)]
FRICTION = 19.
HEIGHT = .060
DT = .002


def reduced_g1(path):
    """Keep Unitree link frames and inertias. Fixture locks all but the right elbow."""
    tree = ET.parse(path)
    root = tree.getroot()
    for tag in ("asset", "keyframe", "sensor", "default", "actuator"):
        root.remove(root.find(tag))
    root.find("option").attrib.update(timestep=str(DT), integrator="Euler", iterations="15")
    for body in root.iter("body"):
        body.attrib.pop("childclass", None)
        for child in list(body):
            if child.tag in ("geom", "freejoint", "site", "joint"):
                if child.get("name") == "right_elbow_joint":
                    child.set("armature", ".01")
                else:
                    body.remove(child)
            if child.tag == "body" and np.linalg.norm(np.fromstring(child.get("pos", "0 0 0"), sep=" ")) > .005:
                ET.SubElement(body, "geom", type="capsule", size=".025", contype="0",
                              conaffinity="0", fromto="0 0 0 " + child.get("pos"))
    hand = root.find(".//body[@name='right_wrist_yaw_link']")
    ET.SubElement(hand, "geom", name="punch", pos=".10 0 -.05", type="sphere", size=".02",
                  friction=".05", solref=".005 1")
    actuator = ET.SubElement(root, "actuator")
    ET.SubElement(actuator, "position", joint="right_elbow_joint", kp="350", kv="12",
                  ctrlrange="-.4 .4")
    return ET.tostring(root, encoding="unicode")


def scene(xml, part):
    mass, travel, stiffness = part
    root = ET.fromstring(xml)
    robot = mj.MjModel.from_xml_string(xml)
    state = mj.MjData(robot)
    mj.mj_forward(robot, state)
    x, y, z = state.geom("punch").xpos
    top = z - .02
    world = root.find("worldbody")
    ET.SubElement(world, "geom", type="box", size=".07 .07 .01",
                  pos=f"{x} {y} {top - HEIGHT - .01}", contype="0", conaffinity="0")
    cap = ET.SubElement(world, "body", name="cap", pos=f"{x} {y} {top + travel*.001 - .008}")
    ET.SubElement(cap, "joint", name="compression", type="slide", axis="0 0 1",
                  stiffness=str(stiffness), damping="6", frictionloss=str(FRICTION),
                  solreffriction=".004 1", solimpfriction=".999 .999 .001")
    ET.SubElement(cap, "geom", name="lid", type="box", size=".055 .055 .008", mass=str(mass),
                  friction=".05", solref=".005 1", rgba=".2 .6 .9 1")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    data.qpos[0] = -.22
    data.ctrl[0] = -.22
    mj.mj_forward(model, data)
    return model, data


def features(part):
    mass, travel, stiffness = part
    reaction = FRICTION + stiffness * travel / 1000 - mass * 9.81
    return {"load": (reaction - 23.) / 12.}


def cycle(xml, part, angle=None, device=None):
    """The demonstration servo uses a displacement gauge. Replay uses its learned command."""
    model, data = scene(xml, part)
    if device:
        import warp as wp
        import mujoco_warp as mjw
        wp.set_device(device)
        wm = mjw.put_model(model)
        wd = mjw.put_data(model, data, nconmax=8, njmax=32)
    command = -.002 if angle is None else angle
    trace = []
    for i in range(150):
        if angle is None and 50 <= i < 110:
            command += .18 * max(0., part[1] * .001 + float(data.qpos[1]))
        fraction = max(0., min(1., i/50, (135-i)/25))
        action = -.22 + fraction * (command + .22)
        if device:
            wd.ctrl.fill_(float(action))
            for _ in range(5):
                mjw.step(wm, wd)
            q = wd.qpos.numpy()[0]
        else:
            data.ctrl[0] = action
            mj.mj_step(model, data, nstep=5)
            q = data.qpos
        trace.append([float(q[0]), float(1000*HEIGHT + part[1] + 1000*q[1])])
    path = np.asarray(trace)
    if not np.isfinite(path).all():
        raise RuntimeError("nonfinite physics")
    error = abs(path[-1, 1] - HEIGHT*1000)
    ok = error <= 1.5 and np.ptp(path[-10:, 1]) < .2 and path[-1, 0] < -.15
    return dict(part=part, command=command, height_mm=float(path[-1, 1]), error_mm=float(error),
                passed=bool(ok), trace=trace)


def experiment(xml, device=None):
    memory = TaskMemory()
    demos = []
    for part in TEACH:
        row = cycle(xml, part)
        if not row["passed"]:
            raise RuntimeError(f"teaching failed at {part}, height {row['height_mm']:.2f} mm")
        memory.observe("press", features(part), [row["command"] * 1000])
        demos.append(row)
    trials = []
    for part in TEST:
        prediction = memory.predict("press", features(part))
        if prediction.value is None:
            raise RuntimeError(prediction.reason)
        for mode, command in (("fixed", demos[0]["command"]), ("learned", float(prediction.value[0]) / 1000)):
            trials.append(dict(mode=mode, **cycle(xml, part, command, device)))
    return dict(engine="mujoco-warp " + device if device else "mujoco",
                demos=demos, trials=trials, network=memory.summary())


if __name__ == "__main__":
    source = ROOT / "mujoco/mujoco_menagerie/unitree_g1/g1.xml"
    xml = reduced_g1(source)
    report = experiment(xml, sys.argv[1] if len(sys.argv) > 1 else None)
    for row in report["trials"]:
        print(row["mode"], row["part"], round(row["height_mm"], 3), row["passed"])
