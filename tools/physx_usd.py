"""Package test 01 as a standalone, time-sampled OpenUSD replay."""
import json
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Gf, Vt

from physx_video import Display, PIVOT, RUN, TRACE


def export(path):
    row = json.loads(TRACE.read_text())['trials'][2]
    if row['mode'] != 'rbf':
        raise ValueError('expected RBF replay')
    scene = Display()
    m, d = scene.model, scene.data
    mj.mj_forward(m, d)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage,'/USK')
    stage.SetDefaultPrim(root.GetPrim())
    arm = UsdGeom.Xform.Define(stage,'/USK/Elbow')
    arm.AddTranslateOp().Set(Gf.Vec3d(*PIVOT))
    angle = arm.AddRotateYOp()
    slide = UsdGeom.Xform.Define(stage,'/USK/Seal').AddTranslateOp()
    stage.SetTimeCodesPerSecond(100)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(row['trace'])-1)
    for i,(deg,h,_) in enumerate(row['trace']):
        angle.Set(deg,i)
        slide.Set(Gf.Vec3d(0,0,(h-60)/1000),i)
    materials = {}
    for i in range(m.nmat):
        mat = UsdShade.Material.Define(stage,f'/USK/Materials/M{i}')
        shader = UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        rgb = Gf.Vec3f(*map(float,m.mat_rgba[i,:3]**2))
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(rgb)
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.39)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        materials[i] = mat
    for i in range(m.ngeom):
        kind = mj.mjtGeom(int(m.geom_type[i]))
        owner = m.geom_bodyid[i]
        parent, origin = '/USK', np.zeros(3)
        if owner:
            while owner and not m.body_dofnum[owner]:
                owner=m.body_parentid[owner]
            if owner:
                if owner==m.joint('slide').bodyid[0]:
                    parent='/USK/Seal'
                else:
                    parent, origin='/USK/Elbow', PIVOT
        name = f'{parent}/Part{i}'
        size=m.geom_size[i]
        scale=np.ones(3)
        if kind==mj.mjtGeom.mjGEOM_MESH:
            mesh=m.mesh(m.geom_dataid[i])
            geo=UsdGeom.Mesh.Define(stage,name)
            a,b=mesh.vertadr[0],mesh.faceadr[0]
            points=m.mesh_vert[a:a+mesh.vertnum[0]]
            faces=m.mesh_face[b:b+mesh.facenum[0]]
            geo.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            geo.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
            geo.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces),3))
            geo.CreateSubdivisionSchemeAttr('none')
        elif kind==mj.mjtGeom.mjGEOM_CYLINDER:
            geo=UsdGeom.Cylinder.Define(stage,name)
            geo.CreateRadiusAttr(size[0])
            geo.CreateHeightAttr(2*size[1])
        elif kind==mj.mjtGeom.mjGEOM_SPHERE:
            geo=UsdGeom.Sphere.Define(stage,name)
            geo.CreateRadiusAttr(size[0])
        elif kind in (mj.mjtGeom.mjGEOM_BOX,mj.mjtGeom.mjGEOM_PLANE):
            geo=UsdGeom.Cube.Define(stage,name)
            scale=size if kind==mj.mjtGeom.mjGEOM_BOX else (1.6,1.6,.001)
        else:
            raise ValueError(kind)
        matrix=Gf.Matrix4d(1.)
        matrix.SetRotateOnly(Gf.Matrix3d(d.geom_xmat[i].reshape(3,3).T.tolist()))
        matrix.SetTranslateOnly(Gf.Vec3d(*(d.geom_xpos[i]-origin)))
        geo.AddTransformOp().Set(Gf.Matrix4d().SetScale(Gf.Vec3d(*scale))*matrix)
        UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(materials[m.geom_matid[i]])
    scene.close()
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'G1.usdc'
        stage.GetRootLayer().Export(str(file))
        with Sdf.ZipFileWriter.CreateNew(str(path)) as archive:
            archive.AddFile(str(file),file.name)
    check=Usd.Stage.Open(str(path))
    assert check.GetPrimAtPath('/USK/Elbow').GetAttribute('xformOp:rotateY').GetNumTimeSamples()==350


if __name__=='__main__':
    export(RUN/'G1.usdz')
