# USK on NVIDIA Omniverse PhysX

[Film in Hebrew](../exam/physx/film/USK-PhysX.mp4) · [3D playback](../exam/physx/G1.usdz) · [Raw samples](../exam/physx/trace.json) · [Memory](../exam/physx/memory.json)

![Recorded press](../exam/physx/film/comparison.jpg)

This run uses [NVIDIA ovphysx](https://pypi.org/project/ovphysx/) on a Linux ARM64 CPU. Isaac Sim and RTX rendering were unavailable. The dynamic [OpenUSD scene](../exam/physx/press.usda) for test 01 contains a fixed mount, an approximate G1 elbow and spherical tool, a sliding cap and a linear spring representing a seal. It models one pressing operation. The body is fixed and the part is already aligned. The film uses MuJoCo OpenGL for forward kinematics and display only. The USDZ contains time-sampled geometry for the first RBF test. The G1 exterior, roller line and workshop are visual context. The other parts stay stationary. See [Unitree license](../exam/physx/Unitree-LICENSE.txt).

## Protocol

The simulator varies cap mass, excess height and spring stiffness. Each run starts from a fresh stage. A common approach ends with a 0 degree drive target. The only input to the existing Gaussian RBF task memory is (measured cap height in mm − 60) / 10 at 1.20 s. Three feedback-controlled demonstrations supply three target angles. After reload, the memory predicts a single command, applied with a scripted ramp and hold. The fixed control uses the mean demonstration command. Least squares fits a straight line to the same three examples. Neither baseline receives privileged part properties.

The benchmark samples at 100 Hz after five 2 ms physics steps. Every sample in the 0.30 s hold (indices 230 through 259) must be within 60 ± 1.5 mm. After withdrawal the cap must rebound to within 0.5 mm of its unloaded reading and the elbow angle must fall below −10 degrees. The film compares the first and last test to the fixed command in orange. The music is synthesized.

| Controller | Passed | Mean of peak absolute hold errors | Worst |
|---|---:|---:|---:|
| Fixed | 2/12 | 3.451 mm | 6.006 mm |
| Linear | 12/12 | 0.524 mm | 1.485 mm |
| RBF | 12/12 | 0.337 mm | 0.886 mm |

At an additional stress point the memory declined the final command after probing due to unstable interpolation. These are 12 matched synthetic cases, one random seed, ideal position sensing and a reduced rigid-body model. They establish neither statistical superiority nor transfer to hardware, deformable materials or complete assembly. The prior MuJoCo Warp film uses a different task and measures after release.

## Reproduction

Use a disposable Linux environment with Python 3.11, libgl1 and libx11-6. Install the optional simulator packages in isolation. Run from the repository root into an unused directory.

```sh
python -m pip install ovphysx==0.8.1.45833638316 ovstage==0.4.0.1794520352 physx-usd-schemas==25.11.2.72696984 warp-lang==1.20.1 numpy==2.4.6
OPENBLAS_NUM_THREADS=1 python isaac/physx_cell.py build/reproduction --workers 2
python -m unittest discover -s tests -p test_physx_cell.py
```

The tests audit the committed traces. For presentation export from those traces on macOS, use Python 3.11 with mujoco, numpy, Pillow with RAQM, imageio, imageio-ffmpeg and usd-core 26.11. Place MuJoCo Menagerie revision da76818e269b82289eba39808e2fb91d679d6994 in mujoco/mujoco_menagerie. The exporter uses the local G1 XML and meshes. The USD script regenerates the bundled playback file.

```sh
python3.11 tools/physx_video.py build/new_film
python3.11 tools/physx_usd.py
```
