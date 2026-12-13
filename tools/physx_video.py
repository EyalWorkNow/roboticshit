"""Render measured ovphysx states. G1 forward kinematics and OpenGL are display only."""
import argparse
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from g1_factory_video import ROOT, ASSET, Replay
from g1_media import writer, mux, sha, font, WHITE, MINT, AMBER, MUTED, BG, LINE
from physx_cell import BASE_Z, DWELL, GOAL, LENGTH, PROBE, RELEASE, TOL, score

PIVOT = np.array([.01577448, -.14679818, .89824278])
BASE = np.array([.29977448, -.14863818, BASE_Z])
RUN = ROOT/'exam/physx'
TRACE = RUN/'trace.json'


def factory(world, assets, shape, base, cap):
    # Align the visual jig with the USD origin (the MJCF wrist frame is rounded).
    base.set('pos', ' '.join(map(str, BASE)))
    g = world.find(".//geom[@name='punch']")
    g.set('pos', '.100002944  -.000002992  -.049984507')
    sky = assets.find("texture[@type='skybox']")
    sky.set('rgb2', '.10 .16 .21')
    for name, rgb in [('lamp', '.65 .89 1'), ('signal', '.01 .9 .65'), ('amber', '1 .34 .02')]:
        ET.SubElement(assets, 'material', name=name, rgba=rgb+' 1', emission='.84')
    def box(pos, size, mat, **kwargs):
        shape(world, 'box', pos, size, mat, **kwargs)
    for x in (-.94, -.52, -.10, .32, .74, 1.16, 1.58):
        box((x,1.34,1.2),(.199,.04,1.2),'face')
        box((x,1.27,1.45),(.172,.05,.36),'iron')
        box((x,1.21,1.74),(.164,.004,.005),'lamp')
        for i in range(12):
            box((x,1.212,1.17+i*.021),(.119,.007,.004),'rubber')
        box((x+.16,1.20,.86),(.01,.01,.13),'alloy')
    for y in (-1.5,-.83,-.16,.51,1.18):
        box((-.86,y,1.15),(.06,.045,1.15),'face')
        box((-.79,y,1.43),(.008,.009,.62),'lamp')
        box((-.85,y,.3),(.08,.076,.30),'gold')
    for z in (.62, 1.03, 1.91):
        box((-.92,0,z),(.04,1.8,.026),'alloy')
        box((-.87,0,z),(.01,1.8,.005),'jade')
    # Stationary feed rollers and spare parts, outside the robot work envelope.
    for y in (.50,.88):
        box((0,y,.61),(1.2,.022,.061),'iron')
        box((0,y-.024,.634),(1.2,.004,.005),'alloy')
        for x in (-.60,.07,.74):
            box((x,y,.28),(.039,.033,.28),'face')
            box((x,y,.055),(.05,.046,.055),'rubber')
    for i in range(40):
        shape(world,'cylinder',(-.93+.052*i,.69,.658),(.024,.171),'alloy',quat='1 1 0 0')
    for x in (-.64,-.29,.06,.41,.76):
        box((x,.69,.7),(.118,.114,.018),'rubber')
        shape(world,'cylinder',(x,.69,.75),(.052,.032),'face')
        box((x,.69,.79),(.055,.055,.008),'gold')
    for i in range(21):
        box((-.66+.081*i,.474,.591),(.018,.003,.014),'gold',quat='1 0 .3 0')
    for y in (-.55,.39):
        box((.06,y,.001),(.69,.012,.001),'gold')
    # Machined guide rods, table witness marks and status tower.
    for side in (-1,1):
        shape(base,'cylinder',(.004,.084*side,.031),(.005,.051),'alloy')
        shape(base,'cylinder',(.004,.084*side,.083),(.007,.002),'rubber')
        for i in range(9):
            shape(base,'box',(.010,.084*side,.008*i),(.001,.004,.00055),'signal' if i==7 else 'iron')
        shape(cap,'box',(0,.07*side,0),(.011,.015,.004),'face')
        shape(cap,'cylinder',(.004,.084*side,0),(.009,.007),'iron')
    for z in (-.11,-.15,-.19,-.23):
        shape(base,'box',(.067,0,z),(.001,.05,.003),'rubber')
    for i in range(12):
        shape(base,'box',(-.096+i*.017,-.115,-.075),(.004,.001,.011),'gold',quat='1 0 .3 0')
    shape(world,'cylinder',(-.68,.90,.924),(.018,.29),'alloy')
    for i,mat in enumerate(('signal','rubber','amber','rubber')):
        shape(world,'cylinder',(-.68,.90,1.22+i*.036),(.036,.018),mat)


class Display(Replay):
    def __init__(self):
        super().__init__(factory)

    def render(self, sample, camera, turn):
        angle, height, _ = sample
        self.data.joint('right_elbow_joint').qpos[0] = np.deg2rad(angle)
        self.data.joint('slide').qpos[0] = (height-GOAL) / 1000
        mj.mj_forward(self.model, self.data)
        a = np.deg2rad(angle)
        tool = PIVOT + [.284*np.cos(a)-.060*np.sin(a), -.00184, -.060*np.cos(a)-.284*np.sin(a)]
        if (np.linalg.norm(self.data.geom('punch').xpos-tool) > 1e-5 or
                abs(self.data.geom('lid').xpos[2]+.008-BASE_Z-height/1000) > 1e-7):
            raise RuntimeError('visual mismatch')
        views = {
            'wide': (1152, 984, (.115, -.04, .687), 2.38, 130, -11),
            'mid': (1152, 984, (.13, -.058, .971), 1.35, 129, -11),
            'macro': (1152, 984, BASE+[0,0,.063], .395, 121, -12),
            'pair': (842, 526, BASE+[0,0,.072], .32, 114, -9)
        }
        width, h, look, dist, az, el = views[camera]
        if camera not in self.renderers:
            self.renderers[camera] = mj.Renderer(self.model, h, width)
        r = self.renderers[camera]
        self.cam.lookat[:] = look
        self.cam.distance, self.cam.azimuth, self.cam.elevation = dist, az+turn, el
        r.update_scene(self.data, camera=self.cam)
        return Image.fromarray(r.render())


def film(out):
    report = json.loads(TRACE.read_text())
    rows = report['trials']
    for row in rows + report['demos']:
        if any(row[k] != v for k,v in score(row['trace']).items()):
            raise ValueError('corrupt result')
    if report['challenge']['command_deg'] is not None:
        raise ValueError('expected refusal')
    out.mkdir(exist_ok=False, parents=True)
    r = Display()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            silent = Path(tmp)/'silent.mp4'
            with writer(silent) as movie:
                for n,row in enumerate([report['demos'][0], report['demos'][1], rows[2],
                                        rows[-1], report['challenge'], rows[2]]):
                    print('shot', n, flush=True)
                    count = (100,100,175,175,125,150)[n]
                    for j in range(count):
                        t = min(349, (j*2+1 if n in (2,3) else j*4+1))
                        if n==5:
                            t = 349
                        q = row['trace'][t]
                        turn = 32*(j/count-.5)
                        view = ['wide','mid','macro','mid','macro','wide'][n]
                        im = Image.new('RGB',(1920,1080), BG)
                        im.paste(r.render(q,view,turn),(0,96))
                        d = ImageDraw.Draw(im)
                        def he(y,s,size=36,color=WHITE):
                            d.text((1860,y),s,font=font(size,bold=True),fill=color,anchor='rm',direction='rtl')
                        def en(x,y,s,size=30,color=WHITE):
                            d.text((x,y),s,font=font(size,mono=True),fill=color,anchor='lm')
                        en(45,48,'USK    /    G1     +     NVIDIA PhysX    /    CPU',30,MINT)
                        he(48,'שחזור סימולציה    •    גוף מקובע ומרפק פעיל אחד',28,MUTED)
                        d.line((0,94,1920,94),LINE,2)
                        if n==5:
                            he(215,'מבחן על 12 חלקים',62)
                            he(315,'עמידה ביעד וממוצע הסטייה המרבית',33,MUTED)
                            for k,title in enumerate(['פקודה קבועה','חיזוי ליניארי','רשת הזיכרון']):
                                y=441+k*146
                                group=rows[k::3]
                                he(y,title,37)
                                en(1194,y,f"{sum(a['passed'] for a in group):2d}/12",38,MINT if k==2 else WHITE)
                                en(1390,y,f"{np.mean([a['max_error_mm'] for a in group]):.3f} mm",31,MINT)
                                d.line((1194,y+68,1860,y+68),LINE,2)
                            he(907,'בחלק נוסף הרשת נמנעה מלחיצה',35,AMBER)
                            he(986,'נבדק שלב לחיצה בלבד בתנאי סימולציה',31,MUTED)
                        else:
                            titles=['כמה ללחוץ?','שלוש הדגמות','חלק חדש  /  01','חלק חדש  /  12','מחוץ לטווח']
                            sub=['לחיצת אטם לגובה אחיד','בקר משוב מדגים והרשת זוכרת','הרשת מקבלת מדידת גובה אחת','אותה רשת, בלי אימון נוסף','הרשת מוותרת על הלחיצה אחרי המגע']
                            he(208,titles[n],60)
                            he(294,sub[n],34,MINT)
                            m,mm,k=row['part']
                            en(1210,382,f'{1000*m:.0f} g   /   {60+mm} mm   /   {k} N/m',30,MUTED)
                            he(477,'גובה המכסה במ״מ',32)
                            en(1200,481,f'{q[1]:.2f}',68,MINT)
                            def point(i,h):
                                return 1210+int(650*i/349), int(825-6*(h-54))
                            d.rectangle((1210,780,1860,798),fill='#1b554b')
                            d.line((1210,789,1860,789),MINT,2)
                            for a,color in ([(rows[3*(0 if n==2 else 11)],AMBER)] if n in (2,3) else [])+[(row,WHITE)]:
                                d.line([point(i,s[1]) for i,s in enumerate(a['trace'][:t+1])],color,5)
                            he(876,'יעד בהחזקה למשך 0.30 שניות',31)
                            en(1205,876,'60 ± 1.5',31,MINT)
                            he(984,('בכתום מוצגת פקודה קבועה' if n in (2,3) else
                                     'נסיגה ללא פקודת המשך' if n==4 else 'נתוני החלק מוצגים לצופה'),32,AMBER)
                            if n in (2,3) and t>=RELEASE-1:
                                d.rectangle((44,922,565,1036),fill=BG)
                                en(72,978,f"MAX ERROR   {row['max_error_mm']:.3f} mm",32,MINT)
                        if n==2 and j==129:
                            im.save(out/'comparison.jpg',quality=95)
                        movie.append_data(np.asarray(im))
            target=Path(tmp)/'USK-PhysX.mp4'
            info=mux(silent,target)
            target.replace(out/target.name)
            info.update(path=target.name,trace_sha256=sha(TRACE),asset_sha256=sha(ASSET),
                        playback='25 fps. Trials 1 and 12 at half speed, other clips 1x plus holds.',
                        visual='OpenGL via MuJoCo, decorative station and fixed G1 mesh. Physics from ovphysx.')
            (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    finally:
        r.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    film(parser.parse_args().output)
