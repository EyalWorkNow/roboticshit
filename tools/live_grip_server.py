"""Render the online gripper state on the seven-axis G1 arm."""
import argparse
import base64
from io import BytesIO
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image

from g1_factory_video import ASSET, presentation_scene
from live_press_server import run_viewer
from physx_video import factory
from laminate import Arm
from fragile_grip import HALF, TRAVEL, MEMORY, Session

ORIGIN = np.array([.29, -.26, .71])
OFFSET = .061


def cell(world, assets, shape, base, cap):
    factory(world, assets, shape, base, cap)
    world.remove(base)
    # Restore the seven right arm joints locked in the earlier elbow-only scene.
    source = ET.parse(ASSET)
    for old in source.findall(".//body"):
        joint = old.find("joint")
        if joint is None or not joint.get("name", "").startswith(("right_shoulder", "right_wrist")):
            continue
        world.find(f".//body[@name='{old.get('name')}']").append(joint)
    hand = world.find(".//body[@name='right_wrist_yaw_link']")
    for geom in hand.findall("geom"):
        if geom.get("mesh") != "right_wrist_yaw_link":
            hand.remove(geom)
    shape(hand, "box", (.066, 0, 0), (.045, .021, .021), "alloy")
    shape(hand, "cylinder", (.10, 0, -.027), (.024, .026), "iron")
    shape(hand, "cylinder", (.10, 0, -.043), (.025, .003), "signal")
    shape(hand, "box", (.10, 0, -.068), (.031, .068, .015), "iron")
    shape(hand, "box", (.131, 0, -.068), (.001, .061, .008), "face")
    for y in [-.054, 0, .054]:
        shape(hand, "cylinder", (.133, y, -.068), (.003, .001), "alloy", quat="1 0 1 0")

    def moving(name):
        return ET.SubElement(world, "body", name=name, mocap="true")

    for sign in (-1, 1):
        jaw = moving(f"pad{sign}")
        shape(jaw, "box", (0, sign*.005, .037), (.017, .005, .034), "alloy")
        shape(jaw, "box", (0, 0, 0), (.020, .006, .019), "rubber")
        shape(jaw, "box", (0, sign*.007, 0), (.020, .002, .019), "iron")
        shape(jaw, "box", (0, sign*.010, .017), (.0205, .002, .002), "signal")

    stand = ET.SubElement(world, "body", pos=" ".join(map(str, ORIGIN)))
    shape(stand, "box", (0, TRAVEL/2, -.031), (.136, .236, .027), "iron")
    shape(stand, "box", (0, TRAVEL/2, -.004), (.136, .235, .004), "alloy")
    shape(stand, "box", (0, TRAVEL/2, -.35), (.079, .186, .29), "face")
    shape(stand, "box", (0, TRAVEL/2, -.67), (.116, .225, .04), "iron")
    for y, color in ((0, "amber"), (TRAVEL, "signal")):
        shape(stand, "box", (0, y, .0001), (.079, .077, .0001), "rubber")
        shape(stand, "box", (.137, y, -.027), (.001, .07, .003), color)
        for sign in (-1, 1):
            shape(stand, "box", (.066*sign, y, .0004), (.0013, .065, .0002), color)
            shape(stand, "box", (0, y+.064*sign, .0004), (.066, .0013, .0002), color)
    for i in range(22):
        shape(stand, "box", (.118, -.115 + .02*i, .0002), (.008, .001, .0002), "face")

    item = moving("product")
    for name, z, h, depth, mat in [
            ("shell", 0, .032, .023, "alloy"), ("foot", -.029, .0028, .0234, "iron"),
            ("label", 0, .017, .0233, "alloy"), ("stripe", .011, .002, .0235, "iron"),
            ("rim", .030, .002, .0234, "alloy")]:
        shape(item, "box", (0, 0, z), (depth, .039, h), mat, name=name)
    for i, length in enumerate((.010, .006, .009)):
        shape(item, "box", (.0236, 0, .003-i*.004), (.0003, length, .0007), "iron")
    shape(item, "cylinder", (0, 0, .035), (.011, .003), "iron")
    shape(item, "cylinder", (0, 0, .042), (.013, .005), "gold")
    shape(item, "cylinder", (0, 0, .047), (.011, .0006), "alloy")


class GripCamera:
    def __init__(self):
        self.model, _ = presentation_scene(cell)
        self.data = mj.MjData(self.model)
        self.camera = mj.MjvCamera()
        self.renderer = mj.Renderer(self.model, height=680, width=880)
        self.arm = Arm()
        self.shell = self.model.geom("shell")
        self.shell.matid[0] = -1

    def image(self, pose, detail):
        q = np.asarray(pose["q"])
        width = pose["part"][1] / 2000
        tool = ORIGIN + [0, q[0], HALF + q[1]]
        self.arm.move(tool + [0, 0, OFFSET])
        data = self.data
        data.qpos[:] = self.arm.q
        for name in ("shell", "foot", "label", "stripe", "rim"):
            self.model.geom(name).size[1] = width if name == "shell" else width - .00025
        self.shell.rgba[:] = (1, .04, .025, 1) if pose["damage"] else (
            (.05, .72, .66, 1) if width < .023 else (.91, .37, .055, 1)
            if width < .033 else (.14, .39, .94, 1))
        for i, sign in enumerate((-1, 1)):
            data.mocap_pos[i] = tool + [0, sign*(width+.012-q[2+i]), 0]
        data.mocap_pos[2] = ORIGIN + q[4:7]
        data.mocap_quat[2] = q[7:11]
        mj.mj_forward(self.model, data)
        wrist = data.body("right_wrist_yaw_link")
        bracket = wrist.xpos + wrist.xmat.reshape(3, 3) @ [.10, 0, -.09]
        if np.linalg.norm(bracket - tool - [0, 0, OFFSET]) > .0001:
            raise RuntimeError("Arm is not aligned with the gripper")
        cam = self.camera
        cam.lookat[:] = ORIGIN + [0, q[0], .068 + q[1]*.55] if detail else (.157, -.094, .961)
        cam.distance, cam.azimuth, cam.elevation = (.42, 148, -15) if detail else (1.36, 139, -10)
        self.renderer.update_scene(data, camera=cam)
        out = BytesIO()
        Image.fromarray(self.renderer.render()).save(out, "JPEG", quality=89)
        return base64.b64encode(out.getvalue()).decode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    run_viewer(args.port, args.open, Session(MEMORY), GripCamera(), "demo/live_grip.html",
               lambda trial: trial.done)
