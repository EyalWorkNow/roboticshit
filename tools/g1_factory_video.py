"""Replay recorded G1 press trials with Menagerie meshes and Hebrew telemetry.

No dynamics are run in the presentation scene. Only the elbow angle and the
vertical slide move. The stand, guide and studio are non-contact visuals.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from g1_media import writer, mux, sha, WHITE, MINT, MUTED, AMBER, LINE, BG, font

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'isaac'))
from g1_factory import HEIGHT, TEST, TEACH, reduced_g1, scene

ASSET = ROOT / 'mujoco/mujoco_menagerie/unitree_g1/g1.xml'
TRACE = ROOT / 'exam/g1_factory/showcase/trace.json'
FPS = 25
STRIDE = 2
SAMPLES = 150
TARGET = 1000*HEIGHT
RED = '#ff9579'


def validate(report):
    if report['engine'] != 'mujoco-warp cpu' or len(report['demos']) != 2 or len(report['trials']) != 8:
        raise ValueError('Expected the two demonstrations and eight Warp trials')
    for i, row in enumerate(report['demos'] + report['trials']):
        part = TEACH[i] if i < 2 else TEST[(i-2)//2]
        data = np.asarray(row['trace'])
        if tuple(row['part']) != part or data.shape != (SAMPLES, 2) or not np.isfinite(data).all():
            raise ValueError('Invalid episode or samples')
        if i >= 2 and row['mode'] != ('fixed', 'learned')[i % 2]:
            raise ValueError('Unpaired comparison')
        h = data[-1, 1]
        passed = abs(h-TARGET) <= 1.5 and np.ptp(data[-10:, 1]) < .2 and data[-1, 0] < -.15
        if h != row['height_mm'] or bool(passed) != row['passed'] or abs(h-TARGET) != row['error_mm']:
            raise ValueError('Score and recorded motion disagree')


def presentation_scene(dress=None):
    root = ET.parse(ASSET).getroot()
    root.find('compiler').set('meshdir', str(ASSET.parent / 'assets'))
    for tag in ('keyframe', 'sensor', 'actuator'):
        root.remove(root.find(tag))
    world = root.find('worldbody')
    for body in world.iter('body'):
        for item in list(body):
            if item.tag in ('joint', 'freejoint', 'site') or (
                    item.tag == 'geom' and item.get('class') != 'visual'):
                if item.get('name') != 'right_elbow_joint':
                    body.remove(item)
    for light in world.findall('light'):
        world.remove(light)
    ctl, ref = scene(reduced_g1(ASSET), TEST[0])
    ref.qpos[0] = 0
    mj.mj_forward(ctl, ref)
    x, y, z = ref.geom('punch').xpos - [0, 0, .020 + HEIGHT]
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth="1200", offheight="1000", fovy="36")
    ET.SubElement(visual, 'quality', offsamples="4", shadowsize="2048")
    ET.SubElement(visual, 'map', znear=".001", shadowscale="1.3")
    ET.SubElement(visual, 'headlight', ambient=".30 .32 .37", diffuse=".36 .37 .40", specular=".25 .25 .25")
    ET.SubElement(world, 'light', pos="1 -1 2.6", dir="-.4 .5 -1", directional="true",
                  diffuse=".67 .64 .6", specular=".5 .48 .46")
    ET.SubElement(world, 'light', pos="-.7 .9 1.7", dir=".5 -.6 -.3", directional="true",
                  diffuse=".38 .57 .74", castshadow="false")
    assets = root.find('asset')
    assets.find("material[@name='black']").set('rgba', '.13 .15 .19 1')
    ET.SubElement(assets,'texture',type='skybox',builtin='gradient',rgb1='.025 .065 .12',
                  rgb2='.19 .28 .35',width='256',height='256')
    for name, color in [('iron', '.11 .166 .215'), ('alloy', '.45 .55 .62'), ('jade', '.04 .59 .5'),
                        ('rubber', '.041 .058 .076'), ('gold', '.98 .47 .065'), ('face', '.22 .30 .36')]:
        ET.SubElement(assets, 'material', name=name, rgba=color+' 1', specular='.45', shininess='.55')

    def shape(parent, kind, pos, size, material, **extra):
        def vec(values):
            return ' '.join(map(str, values))
        return ET.SubElement(parent, 'geom', type=kind, pos=vec(pos), size=vec(size), material=material,
                             contype='0', conaffinity='0', **extra)

    shape(world,'plane',(0,0,-.002),(5,5,.1),'iron')
    for s in np.arange(-2., 2., .5):
        shape(world, 'box',(s,0,-.001),(.001,3,.0003),'face')
        shape(world, 'box',(0,s,-.001),(3,.001,.0003),'face')
    for i in range(-7, 8):
        shape(world, 'box',(-1.1,i*.302,1.2),(.03,.15,1.2),'iron')
        if i % 3 == 0:
            shape(world, 'box',(-1.065,i*.302+.13,1.35),(.004,.004,.6),'jade')
    shape(world, 'box',(.4,1.8,1.2),(1.5,.02,1.2),'iron')
    shape(world, 'box',(.4,1.77,.8),(1.5,.01,.008),'jade')
    hand = world.find(".//body[@name='right_wrist_yaw_link']")
    shape(hand,'cylinder',(.10,0,-.025),(.025,.019),'iron')
    shape(hand,'cylinder',(.10,0,-.040),(.0255,.003),'jade')
    shape(hand,'sphere',(.10,0,-.05),(.020,),'alloy',name='punch')
    base = ET.SubElement(world, 'body', pos=f'{x} {y} {z}')
    shape(base,'box',(0,0,-.01),(.07,.07,.01),'alloy')
    shape(base,'box',(0,0,-.037),(.112,.114,.017),'iron')
    shape(base,'box',(0,0,-.055),(.113,.115,.002),'jade')
    shape(base,'box',(0,0,-.078),(.112,.114,.021),'iron')
    shape(base,'box',(0,0,-.38),(.066,.075,.283),'face')
    shape(base,'box',(0,0,-.708),(.105,.106,.05),'iron')
    shape(base,'cylinder',(0,0,.020),(.038,.020),'rubber')
    for dx in (-.085,.085):
        for dy in (-.085,.085):
            shape(base,'cylinder',(dx,dy,-.018),(.006,.0025),'alloy')
            shape(base,'cylinder',(dx,dy,-.015),(.003,.0006),'rubber')
    cap = ET.SubElement(base,'body',pos='0 0 .052')
    ET.SubElement(cap,'joint',name='slide',type='slide',axis='0 0 1')
    shape(cap,'box',(0,0,0),(.055,.055,.008),'gold',name='lid')
    shape(cap,'cylinder',(0,0,-.027),(.031,.019),'alloy')
    if dress is not None:
        dress(world, assets, shape, base, cap)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return model, (x,y,z)


class Replay:
    def __init__(self, dress=None):
        self.model, self.base = presentation_scene(dress)
        self.data = mj.MjData(self.model)
        self.cam = mj.MjvCamera()
        self.renderers = {}

    def frame(self, sample, camera='main', turn=0):
        angle, height = sample
        self.data.joint('right_elbow_joint').qpos[0] = angle
        self.data.joint('slide').qpos[0] = (height-TARGET) / 1000
        mj.mj_forward(self.model, self.data)
        x,y,z = self.base
        measured = (self.data.geom('lid').xpos[2] + .008 - z)*1000
        if abs(measured-height) > 1e-6:
            raise RuntimeError('Replayed height drifted from trace')
        if camera == 'detail':
            width, h = 504, 420
            look, dist, az, el = (x,y,z+.064), .39, 119, -12
        elif camera == 'hero':
            width, h = 1040, 912
            look, dist, az, el = (.095,-.03,.67), 2.48, 112+turn, -10
        else:
            width, h = 800, 858
            look, dist, az, el = (.111,-.056,.97), 1.25, 128+turn, -9
        if camera not in self.renderers:
            self.renderers[camera] = mj.Renderer(self.model, h, width)
        r = self.renderers[camera]
        self.cam.lookat[:] = look
        self.cam.distance, self.cam.azimuth, self.cam.elevation = dist, az, el
        r.update_scene(self.data, camera=self.cam)
        return Image.fromarray(r.render())

    def close(self):
        for r in self.renderers.values():
            r.close()


def card(r, report, stage, index, turn=0):
    im = Image.new('RGB', (1920,1080), BG)
    d = ImageDraw.Draw(im)

    def he(x,y,s,size=35,color=WHITE,bold=False):
        f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
        d.text((x,y),s,fill=color,font=f,anchor='rm',direction='rtl')

    def en(x,y,s,size=28,color=WHITE):
        d.text((x,y),s,font=font(size,mono=True),anchor='lm',fill=color)

    en(44,48,'USK   /   UNITREE G1',31,MINT)
    he(1874,48,'ניסוי לחיצה   /   סימולציה עם גוף מקובע ומכסה מיושר מראש',29,MUTED)
    d.line((44,90,1876,90),LINE,2)
    d.line((44,991,1876,991),LINE,2)
    en(44,1034,'MuJoCo Warp   /   CPU REPLAY',24,MUTED)
    demos, trials = report['demos'],report['trials']
    if stage in (-1,6):
        im.paste(r.frame(demos[0]['trace'][0], 'hero', turn),(0,83))
        if stage == -1:
            he(1868,239,'אותו גובה סופי',77,WHITE,True)
            he(1868,330,'גם כשהחלק משתנה',72,MINT,True)
            he(1868,485,'היעד אחרי שחרור הלחץ',40,MUTED)
            en(1290,585,'60  ±  1.5 mm',69)
            he(1868,755,'שתי הדגמות מלמדות את הרשת',39)
            he(1868,814,'כמה לסובב את המרפק בכל עומס.',39)
            he(1874,1034,'ארבעה שילובים חדשים של מסה, גובה וקשיחות',30,MUTED)
        else:
            he(1868,202,'כמה חלקים עמדו ביעד?',56,WHITE,True)
            for i,(title, rows) in enumerate([('הרשת שלמדה',trials[1::2]),('פקודה קבועה',trials[::2])]):
                y = 351+i*152
                he(1868,y,title,44)
                en(1110,y,f"{sum(t['passed'] for t in rows)} / 4",64,MINT if not i else AMBER)
                d.line((1110,y+75,1868,y+75),LINE,2)
            err=max(t['error_mm'] for t in trials[1::2])
            he(1868,682,'הסטייה המרבית של הרשת',39,MUTED)
            en(1440,776,f'{err:.3f} mm',72,MINT)
            he(1874,1034,'נבדק שלב לחיצה אחד עם נתוני חומר ידועים מראש',29,MUTED)
        return im

    demo = stage < 2
    row = demos[stage] if demo else trials[2*(stage-2)+1]
    sample = row['trace'][index]
    mass, travel, k = row['part']
    im.paste(r.frame(sample,turn=turn),(40,110))
    d.rectangle((60,130,332,184),fill=BG)
    en(78,158,'G1   /   TEACH' if demo else 'G1   /   USK',25,MINT)
    he(1874,146,('הדגמה ' + str(stage+1) + ' מתוך 2') if demo else
       ('בדיקת חלק ' + str(stage-1) + ' מתוך 4'),48,WHITE,True)
    en(876,148,f"{mass*1000:.0f} g   {k} N/m",31,MINT)
    he(1874,220,f'גובה התחלתי {60+travel} מ״מ     /     יעד 60 מ״מ     /     סבילות 1.5 מ״מ',31,MUTED)
    if demo:
        im.paste(r.frame(sample,'detail'),(1370,294))
        he(1330,364,'מד הגובה מספק משוב',34,WHITE,True)
        he(1330,437,'הבקר מכוון את המרפק',32)
        he(1330,489,'לפי גובה המכסה.',32)
        he(1330,595,'בתום ההדגמה הרשת',32,MINT)
        he(1330,647,'שומרת את הפקודה.',32,MINT)
        he(1874,818,'גובה המכסה',37)
        en(880,818,f"{sample[1]:.3f} mm",61,MINT)
        he(1874,914,'העומס מחושב מנתוני החלק',32,MUTED)
    else:
        for i,trial in enumerate([trials[2*(stage-2)],row]):
            x=858+i*514
            q=trial['trace'][index]
            he(x+500,296,'פקודה קבועה' if i==0 else 'הרשת שלמדה',38,AMBER if i==0 else MINT,True)
            im.paste(r.frame(q,'detail'),(x,336))
            en(x+55,812,f"{q[1]:.3f} mm",52)
            if index == 149:
                he(x+497,911,'בתוך הטווח' if trial['passed'] else 'מחוץ לטווח',39,
                   MINT if trial['passed'] else RED,True)
            else:
                he(x+497,911,'גובה המכסה בזמן התנועה',29,MUTED)
    he(1874,1034,('גובה סופי לאחר נסיגה' if index==149 else 'הילוך איטי   /   חצי מהמהירות בסימולציה'),30,MUTED)
    en(751,1034,f"t = {(index+1)*.01:.2f} s",26)
    return im


def produce(out):
    report=json.loads(TRACE.read_text())
    validate(report)
    out.mkdir(exist_ok=False,parents=True)
    replay=Replay()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            silent=Path(tmp)/'press.mp4'
            with writer(silent) as movie:
                for stage in range(-1,7):
                    print('scene',stage,flush=True)
                    if stage in (-1,6):
                        for turn in np.linspace(-8,8,100 if stage<0 else 125):
                            movie.append_data(np.asarray(card(replay,report,stage,0,turn)))
                        continue
                    for index in range(1,SAMPLES,STRIDE):
                        frame=card(replay,report,stage,index)
                        if stage==4 and index==149:
                            frame.save(out/'comparison.jpg',quality=95)
                        movie.append_data(np.asarray(frame))
                    for _ in range(25 if stage<2 else 50):
                        movie.append_data(np.asarray(frame))
            temp=Path(tmp)/'USK-G1.mp4'
            result=mux(silent,temp)
            target=out/temp.name
            temp.replace(target)
            result.update(path=target.name, trace_sha256=sha(TRACE), g1_sha256=sha(ASSET),
                          source_sha256=sha(Path(__file__)), playback="0.5x, samples 1,3,...,149 (zero based); end holds",
                          visual="G1 meshes and decorative fixture added for replay. Physics has two moving coordinates.",
                          chapters_seconds=[0,4,8,12,17,22,27,32])
            (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        replay.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    produce(parser.parse_args().output)
