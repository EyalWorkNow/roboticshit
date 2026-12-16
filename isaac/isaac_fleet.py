"""Render the fleet contact log with Isaac Sim 4.5 RTX camera sensors."""
from isaacsim import SimulationApp

app = SimulationApp(dict(headless=True, renderer="RayTracedLighting", width=960, height=540,
                         multi_gpu=False, extra_args=["--allow-root"]))
import json
import os
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.camera import Camera
from pxr import UsdGeom
from scipy.spatial.transform import Rotation
from fleet_stage import Stage


def render():
    report = json.loads(Path(os.environ["USK_TRACE"]).read_text())
    folder = Path(os.environ["USK_OUTPUT"])
    folder.mkdir(parents=True, exist_ok=False)
    world = World(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=1/120)
    stage = omni.usd.get_context().get_stage()
    plant = Stage(stage, report["spacing"])
    plant.update(report["frames"][0])
    camera = Camera(prim_path="/World/Cam", resolution=(960, 540))
    world.reset()
    camera.initialize()
    lens = UsdGeom.Camera.Get(stage, "/World/Cam").GetFocalLengthAttr()

    def look(eye, focus, focal):
        front = np.subtract(focus, eye)
        front /= np.linalg.norm(front)
        left = np.cross([0, 0, 1], front)
        left /= np.linalg.norm(left)
        q = Rotation.from_matrix(np.stack([front, left, np.cross(front, left)], axis=1)).as_quat()
        camera.set_world_pose(np.array(eye), np.roll(q, 1))
        lens.Set(focal)

    def wide():
        look((2.32, -.83, 1.56), (.12, -.15, .86), 17.)

    wide()
    for _ in range(40):
        world.step(render=True)
    encoder = imageio_ffmpeg.write_frames(str(folder/"factory.mp4"), (960, 540), fps=10,
                                          codec="libx264", quality=8, output_params=["-movflags", "+faststart"])
    encoder.send(None)
    try:
        for i, frame in enumerate(report["frames"]):
            plant.update(frame)
            robot = frame["robot"]
            if frame["phase"] in ("Find lift-off", "Set grip", "Lift", "Transfer", "Lower", "Release"):
                y = (robot-1)*plant.spacing
                look((1.08, y-.61, 1.13), (.26, y-.15, .85), 26.)
            else:
                wide()
            world.step(render=True)
            rgb = np.ascontiguousarray(camera.get_rgba()[:, :, :3])
            if rgb.shape != (540, 960, 3) or rgb.std() < 1:
                raise RuntimeError(f"Invalid RGB at frame {i}")
            encoder.send(rgb)
            if i % 40 == 0:
                from PIL import Image
                Image.fromarray(rgb).save(folder/f"frame{i}.jpg")
                print("USK FRAME", i, frame["phase"], flush=True)
    finally:
        encoder.close()
    summary = dict(frames=len(report["frames"]), physics="MuJoCo", renderer="Isaac Sim 4.5 RTX",
                   events=[(r["station"], r["mode"], r["result"]) for r in report["events"]])
    (folder/"result.json").write_text(json.dumps(summary))
    print("USK RESULT", summary, flush=True)


try:
    render()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
