"""Headless Isaac Sim 4.5. A kinematic 7-axis G1 with an ideal vacuum cup."""
from isaacsim import SimulationApp

app = SimulationApp(dict(headless=True, renderer='RayTracedLighting', width=800, height=448,
                         multi_gpu=False, extra_args=['--allow-root']))
import json
import os
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.sensors.camera import Camera
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
from scipy.spatial.transform import Rotation

from laminate import ARM, JIG, OUT, PARTS, TABLE, TOOL, Arm, learn, path

OUTPUT = Path(os.getenv('USK_OUTPUT', 'run'))
OUTPUT.mkdir(parents=True, exist_ok=False)
world = World(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=1/120)
stage = omni.usd.get_context().get_stage()
robot = stage.DefinePrim('/World/G1', 'Xform')
robot.GetReferences().AddReference(str(ARM.with_suffix('.usdc')))
links = [UsdGeom.Xformable(stage.GetPrimAtPath(f'/World/G1/Link{k}')).AddTransformOp()
         for k in range(1,8)]
dark, metal, green = (.036,.066,.10), (.28,.36,.41), (.04,.64,.48)


def box(name, center, dims, color):
    geom = UsdGeom.Cube.Define(stage,'/World/'+name)
    geom.CreateSizeAttr(1.)
    geom.AddTranslateOp().Set(Gf.Vec3d(*center))
    geom.AddScaleOp().Set(Gf.Vec3f(*dims))
    geom.CreateDisplayColorAttr([color])


def setup():
    light = UsdLux.DomeLight.Define(stage,'/World/Sky')
    light.CreateIntensityAttr(310.)
    key = UsdLux.DistantLight.Define(stage,'/World/Key')
    key.CreateIntensityAttr(1250.)
    key.AddRotateXYZOp().Set((23.,25.,-24.))
    box('Floor',(0,0,-.02),(5,5,.04),dark)
    box('Wall',(-.82,0,1.),(.03,4,2.),dark)
    for i in range(13):
        box(f'Rib{i}',(-.79,(i-6)*.21,1.),(.04,.012,2.),metal)
    box('Rail',(-.76,0,1.1),(.02,4,.016),green)
    box('Bench',(.31,-.12,.38),(.27,.45,.76),dark)
    world.scene.add(FixedCuboid(prim_path='/World/Table',position=np.array([.31,-.12,TABLE-.023]),
                                size=1.,scale=np.array([.36,.52,.046]),color=np.array(metal)))
    for i,xy in enumerate((JIG,OUT)):
        for s in [-1,1]:
            box(f'Line{i}_{s+1}',(xy[0],xy[1]+s*.045,TABLE+.0001),(.113,.003,.0002),green)
    for i in range(9):
        box(f'Mark{i}',(.49,-.33+.05*i,TABLE-.021),(.001,.026,.019),(.92,.47,.02))
    for k,(radius,z,h,color) in enumerate([(.021,.035,.058,dark),(.025,.005,.010,green)]):
        cup=UsdGeom.Cylinder.Define(stage,f'/World/G1/Link7/Cup{k}')
        cup.CreateHeightAttr(h)
        cup.CreateRadiusAttr(radius)
        cup.AddTranslateOp().Set(Gf.Vec3d(*(TOOL+[0,0,z])))
        cup.CreateDisplayColorAttr([color])
    sheets=[]
    for label,xy,size,mass,color in PARTS:
        sheet=world.scene.add(DynamicCuboid(prim_path='/World/'+label,name=label,
                              position=np.array([*xy,TABLE+size[2]/2+.001]),size=1.,
                              scale=np.asarray(size),mass=mass,color=np.array(color)))
        sheet.set_contact_offset(.001)
        sheet.set_rest_offset(0.)
        sheets.append(sheet)
    return sheets


def view(eye, center):
    front=np.subtract(center,eye)
    front=front/np.linalg.norm(front)
    left=np.cross([0,0,1],front)
    left/=np.linalg.norm(left)
    q=Rotation.from_matrix(np.stack([front,left,np.cross(front,left)],axis=1)).as_quat()
    return np.array(eye),np.roll(q,1)


def bond(lower,upper,index):
    # Model a cured adhesive layer at the measured interface without moving either sheet.
    joint=UsdPhysics.FixedJoint.Define(stage,f'/World/Bond{index}')
    joint.CreateBody0Rel().SetTargets([lower.prim_path])
    joint.CreateBody1Rel().SetTargets([upper.prim_path])
    p,q=lower.get_world_pose()
    u,v=upper.get_world_pose()
    inv=Rotation.from_quat(np.roll(q,-1)).inv()
    # USD joint frames are in local coordinates of the scaled cube.
    delta=inv.apply(u-p) / lower.get_local_scale()
    joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,delta)))
    rot=(inv*Rotation.from_quat(np.roll(v,-1))).as_quat()
    joint.CreateLocalRot0Attr(Gf.Quatf(float(rot[3]),Gf.Vec3f(*map(float,rot[:3]))))


def simulate():
    sheets=setup()
    wide=view((1.20,-1.10,1.43),(.15,-.11,1.01))
    close=view((1.13,-.68,1.42),(.29,-.12,.84))
    camera=Camera(prim_path='/World/Cam',position=wide[0],orientation=wide[1],resolution=(800,448))
    lens=UsdGeom.Camera.Get(stage,'/World/Cam').GetFocalLengthAttr()
    lens.Set(20.)
    world.reset()
    camera.initialize()
    arm=Arm()
    mem=learn()
    mem.save(OUTPUT/'memory.json')
    rows=[]
    held=None
    for _ in range(35):
        world.step(render=True)
    encoder=imageio_ffmpeg.write_frames(str(OUTPUT/'isaac.mp4'),(800,448),fps=20,
             codec='libx264',quality=8,output_params=['-movflags','+faststart'])
    encoder.send(None)

    def poses():
        return np.array([b.get_world_pose()[0] for b in sheets])

    def advance(tip,label,phase):
        if held is not None:
            # A moving world anchor represents the ideal vacuum tool at the solved tip.
            goal=tip-[0,0,PARTS[held][2][2]/2]
            error=goal-sheets[held].get_world_pose()[0]
            if np.linalg.norm(error)>.025:
                raise RuntimeError('lost vacuum contact')
            suction.GetLocalPos0Attr().Set(Gf.Vec3f(*map(float,goal)))
        capture=len(rows)%6==0
        if len(rows) in (420,2340):
            camera.set_world_pose(*close)
            lens.Set(38.)
        if len(rows)==1590:
            camera.set_world_pose(*wide)
            lens.Set(20.)
        world.step(render=capture)
        rows.append([label,phase,arm.q.tolist(),tip.tolist(),held,poses().tolist()])
        if capture:
            rgb=np.ascontiguousarray(camera.get_rgba()[:,:,:3])
            if rgb.shape!=(448,800,3) or rgb.std()<1:
                raise RuntimeError('no usable RTX pixels')
            encoder.send(rgb)
            if len(rows) in (1,901,1801,2701):
                from PIL import Image
                Image.fromarray(rgb).save(OUTPUT/f'view{len(rows)}.jpg')

    try:
        for label,phase,p,end in path(mem,steps=120):
            idx=next((i for i,part in enumerate(PARTS) if part[0]==label),3)
            tip,transforms=arm.move(p)
            for op,(rot,xyz) in zip(links,transforms):
                mat=Gf.Matrix4d(1.)
                mat.SetRotateOnly(Gf.Matrix3d(rot.T.tolist()))
                mat.SetTranslateOnly(Gf.Vec3d(*xyz))
                op.Set(mat)
            advance(tip,label,phase)
            if not end:
                continue
            print('USK',label,phase,poses().round(4).tolist(),flush=True)
            if phase=='pick':
                which=min(idx,2)
                gap=tip-poses()[which]-[0,0,PARTS[which][2][2]/2]
                if np.linalg.norm(gap)>.001:
                    raise RuntimeError(f'cup missed sheet {gap}')
                held=which
                suction=UsdPhysics.FixedJoint.Define(stage,'/World/Vacuum'+label)
                suction.CreateBody1Rel().SetTargets([sheets[held].prim_path])
                suction.CreateLocalPos0Attr(Gf.Vec3f(*map(float,poses()[held])))
            if phase=='lift' and idx==3 and min(poses()[:,2])<TABLE+.04:
                raise RuntimeError('bond failed during lift')
            if phase=='seat':
                for _ in range(25):
                    advance(tip,label,'hold')
                suction.GetJointEnabledAttr().Set(False)
                held=None
                for _ in range(50):
                    advance(tip,label,'release')
                if idx in (1,2):
                    delta=poses()[idx]-poses()[idx-1]
                    delta[2]-=(PARTS[idx][2][2]+PARTS[idx-1][2][2])/2
                    if np.linalg.norm(delta)>.001:
                        raise RuntimeError(f'interface mismatch {delta}')
                    bond(sheets[idx-1],sheets[idx],idx)
        expected=np.array([[*OUT,TABLE+sum(p[2][2] for p in PARTS[:i])+part[2][2]/2]
                           for i,part in enumerate(PARTS)])
        error=np.linalg.norm(np.array([r[-1] for r in rows[-60:]])-expected,axis=2)
        summary=dict(max_error_mm=float(error.max()*1000),passed=bool(error.max()<.002),
                     steps=len(rows),frames=(len(rows)+5)//6,dt=1/120)
        print('RESULT',summary,flush=True)
        (OUTPUT/'result.json').write_text(json.dumps(summary))
    finally:
        encoder.close()
        (OUTPUT/'trace.json').write_text(json.dumps(rows))


try:
    simulate()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
