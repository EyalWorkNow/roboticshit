"""Export G1 neutral pose visual links and joint axes for Isaac Sim."""
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom, Vt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'isaac'))
from laminate import ARM

m = mj.MjModel.from_xml_path(str(ROOT/'mujoco/mujoco_menagerie/unitree_g1/g1.xml'))
d = mj.MjData(m)
mj.mj_forward(m,d)
joints = [i for i in range(m.njnt) if m.joint(i).name.startswith(
    ('right_shoulder', 'right_elbow','right_wrist'))]
assert len(joints)==7
np.savez(ARM,origins=d.xanchor[joints],axes=d.xaxis[joints],limits=m.jnt_range[joints])
owners = {m.jnt_bodyid[j]: k+1 for k,j in enumerate(joints)}
stage = Usd.Stage.CreateInMemory()
stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Robot').GetPrim())
UsdGeom.SetStageMetersPerUnit(stage, 1.)
UsdGeom.SetStageUpAxis(stage,'Z')
for k in range(8):
    UsdGeom.Xform.Define(stage,f'/Robot/Link{k}')
for i in range(m.ngeom):
    if m.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH or m.geom_matid[i]<0:
        continue
    k = owners.get(m.geom_bodyid[i],0)
    mesh = m.mesh(m.geom_dataid[i])
    a,b = mesh.vertadr[0],mesh.faceadr[0]
    v = m.mesh_vert[a:a+mesh.vertnum[0]]@d.geom_xmat[i].reshape(3,3).T + d.geom_xpos[i]
    f = m.mesh_face[b:b+mesh.facenum[0]]
    geo = UsdGeom.Mesh.Define(stage,f'/Robot/Link{k}/Visual{i}')
    geo.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype('f')))
    geo.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
    geo.CreateFaceVertexCountsAttr(Vt.IntArray(len(f),3))
    geo.CreateSubdivisionSchemeAttr('none')
    geo.CreateDisplayColorAttr([tuple(map(float,m.mat_rgba[m.geom_matid[i],:3]))])
stage.GetRootLayer().Export(str(ARM.with_suffix('.usdc')))
