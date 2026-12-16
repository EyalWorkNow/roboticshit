"""USD visualization of recorded MuJoCo free-body and gripper coordinates."""
from pxr import Gf, UsdGeom, UsdLux
import numpy as np
from scipy.spatial.transform import Rotation

from laminate import ARM, TOOL, Arm

DARK, ALLOY, JADE = (.035, .06, .095), (.40, .52, .61), (.025, .86, .6)
GOLD, BLUE, RED = (.98, .38, .025), (.08, .44, .92), (.98, .045, .018)
BASE = np.array([.29, -.26, .71])


def transform(op, position, rotation=None):
    matrix = Gf.Matrix4d(1.)
    if rotation is not None:
        matrix.SetRotateOnly(Gf.Matrix3d(rotation.T.tolist()))
    matrix.SetTranslateOnly(Gf.Vec3d(*map(float, position)))
    op.Set(matrix)


class Stage:
    def __init__(self, stage, spacing):
        self.arms, self.stations = [], []
        self.spacing = spacing
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(350.)
        light = UsdLux.DistantLight.Define(stage, "/World/Key")
        light.CreateIntensityAttr(1350.)
        light.AddRotateXYZOp().Set((25., 20., -20.))

        def box(path, pos, dims, color):
            mesh = UsdGeom.Cube.Define(stage, "/World/" + path)
            mesh.CreateSizeAttr(1.)
            mesh.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
            scale = mesh.AddScaleOp()
            scale.Set(Gf.Vec3f(*dims))
            return mesh.CreateDisplayColorAttr([color]), scale

        box("Floor", (0, 0, -.02), (6, 6, .04), DARK)
        box("Wall", (-.81, 0, 1), (.04, 5, 2.5), DARK)
        for i in range(23):
            y = (i-11)*.18
            box(f"Rib{i}", (-.77, y, 1.), (.03, .016, 2.), ALLOY)
            box(f"Stripe{i}", (.45, y, .002), (.16, .012, .002), GOLD)
        for i, z in enumerate((.65, 1.52)):
            box(f"Line{i}", (-.74, 0, z), (.02, 5, .014), JADE)
        for i in range(3):
            self.arms.append(Arm())
            root = f"Cell{i}"
            offset = (i-1)*spacing
            station = UsdGeom.Xform.Define(stage, "/World/" + root)
            station.AddTranslateOp().Set(Gf.Vec3d(0, offset, 0))
            robot = stage.DefinePrim(f"/World/{root}/G1", "Xform")
            robot.GetReferences().AddReference(str(ARM.with_suffix(".usdc")))
            links = [UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/{root}/G1/Link{k}")).AddTransformOp()
                     for k in range(1, 8)]
            UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/{root}/G1/Link7/Visual70")).MakeInvisible()
            box(root + "/G1/Link7/Adapter", TOOL+[0, 0, .054], (.043, .042, .088), ALLOY)
            box(root + "/G1/Link7/Grip", TOOL+[0, 0, .01], (.065, .127, .03), DARK)
            box(root + "/Bench", (.29, -.16, .32), (.19, .49, .64), DARK)
            box(root + "/Deck", (.29, -.16, .675), (.275, spacing-.003, .07), ALLOY)
            box(root + "/Belt", (.29, -.16, .709), (.19, spacing-.005, .002), DARK)
            signal, _ = box(root + "/Signal", (.43, -.16, .68), (.01, .65, .017), BLUE)
            for j in range(16):
                box(root + f"/Mark{j}", (.405, -.51+j*.046, .711), (.037, .009, .002), GOLD)
            jaws = []
            for j in range(2):
                path = root + f"/Jaw{j}"
                jaws.append(UsdGeom.Xform.Define(stage, "/World/"+path).AddTransformOp())
                box(path+"/Mount", (0, 0, .034), (.034, .009, .051), ALLOY)
                box(path+"/Rubber", (0, 0, 0), (.04, .012, .038), DARK)
                box(path+"/Band", (0, 0, .02), (.041, .013, .003), JADE)
            package = UsdGeom.Xform.Define(stage, "/World/"+root+"/Stock")
            color, scale = box(root+"/Stock/Shell", (0, 0, 0), (.046, .052, .064), GOLD)
            box(root+"/Stock/Lid", (0, 0, .038), (.025, .025, .012), ALLOY)
            box(root+"/Stock/Label", (.023, 0, 0), (.001, .028, .021), ALLOY)
            self.stations.append((links, jaws, package.AddTransformOp(), color, scale, signal))

    def update(self, frame):
        for i, (links, jaws, package, color, scale, signal) in enumerate(self.stations):
            active = i == frame["robot"]
            y, z, left, right = frame["q"][:4] if active else (0., .085, 0., 0.)
            width = frame["part"][1]/1000 if active else .052
            tool = BASE + [0, y, .032+z]
            _, matrices = self.arms[i].move(tool+[0, 0, .061])
            for op, (rot, xyz) in zip(links, matrices):
                transform(op, xyz, rot)
            for j, inward in enumerate((left, right)):
                transform(jaws[j], tool + [0, (2*j-1)*(width/2+.012-inward), 0])
            signal.Set([JADE if active else BLUE])
            scale.Set(Gf.Vec3f(.046, width, .064))
            color.Set([RED if active and frame["damage"] else GOLD])
            q = np.array(frame["q"][4:]) if active else np.array([0, 0, .032, 1, 0, 0, 0])
            transform(package, BASE + q[:3] + [0, frame["feed"] if active else 0, 0],
                      Rotation.from_quat(np.roll(q[3:], -1)).as_matrix())
