"""Rescore exported Isaac Sim frames and measured layer trajectories."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'isaac'))
from laminate import Arm, OUT, PARTS, TABLE


def audit(root):
    rows = json.loads((root/'trace.json').read_text())
    report = json.loads((root/'result.json').read_text())
    if len(rows)!=report['steps'] or report['dt']!=1/120:
        raise ValueError('recording length')
    positions=np.asarray([r[-1] for r in rows])
    if positions.shape != (len(rows),3,3) or not np.isfinite(positions).all():
        raise ValueError('invalid layer measurements')
    arm=Arm()
    for _,_,angles,tip,_,_ in rows:
        arm.q=np.array(angles)
        if not np.all((arm.limits[:,0]<=arm.q)&(arm.q<=arm.limits[:,1])):
            raise ValueError('joint limits')
        np.testing.assert_allclose(arm.forward()[0],tip,atol=1e-6)
    labels=[p[0] for p in PARTS]+['Finished']
    for i,label in enumerate(labels):
        lifting=[r for r in rows if r[0]==label and r[1]=='lift']
        if not lifting or any(r[4]!=min(i,2) for r in lifting):
            raise ValueError(f'missing grip {label}')
        lifted=np.array(lifting[-1][-1])[:,2]
        if np.min(lifted if i==3 else lifted[i]) < TABLE+.04:
            raise ValueError(f'failed lift {label}')
    expected=np.array([[*OUT,TABLE+sum(p[2][2] for p in PARTS[:i])+part[2][2]/2]
                       for i,part in enumerate(PARTS)])
    if any(r[4] is not None or r[1]!='clear' for r in rows[-60:]):
        raise ValueError('still gripping product')
    error=np.linalg.norm(positions[-60:]-expected,axis=2).max()*1000
    if not np.isclose(report['max_error_mm'],error) or error>=2 or not report['passed']:
        raise ValueError(f'final position error {error:.3f} mm')
    return float(error)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print('Verified peak final error (mm)',audit(parser.parse_args().root))
