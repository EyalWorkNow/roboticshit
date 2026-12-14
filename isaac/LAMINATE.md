# Three-layer vibration pad in Isaac Sim

The input stock consists of pre-cut sheets with **nominal** material identities. Boxes use different dimensions and masses. There is no constitutive rubber model, cutting, chemical curing or measurement of vibration damping.

| Stock | Dimensions (mm) | Mass (g) |
|---|---|---:|
| Alloy | 100 × 76 × 10 | 205 |
| Rubber | 90 × 66 × 16 | 105 |
| Cork | 96 × 72 × 13 | 22 |

A stationary Unitree G1 uses seven right arm joints. The controller solves inverse kinematics, checks limits and drives the displayed arm kinematically. The rest of the body is fixed. The arm has no simulated motors or collision geometry. The moving parts and worktop participate in PhysX rigid-body dynamics.

The project's TaskMemory is given two calibration pairs (8 and 18 mm) for a thickness gauge. It estimates the pick and seating offsets for unseen thicknesses. Gauge values come from known dimensions. The operator supplied both calibration labels. Part order, XYZ stock locations, fixture, transfer route and nominal stack height are programmed. This experiment cannot establish that a neural model discovered a manufacturing process or outperformed direct geometry.

A simulated vacuum tool requires alignment within 1 mm and uses a moving world-anchored PhysX fixed joint at the solved tip, offset by half the sheet thickness. The controller stops when tool separation exceeds 25 mm. After each placement it removes suction. Two ideal fixed joints represent adhesive bonds after checking relative sheet positions. During dispatch the tool drives only the top sheet. The lower sheets must lift along with it. After release all three centers must remain within 2 mm of their destinations throughout the last 60 physics steps at 120 Hz. This checks placement and retention under the modeled constraints. It does not measure real bond strength.

## Files

* [Colab notebook](USK_Isaac_RTX.ipynb) sets up isolated user-space dependencies and launches headless Isaac Sim. Select a free T4 runtime. Availability and session duration depend on Colab. No Drive mount or billing setup is needed. NVIDIA license acceptance is required.
* [Controller](laminate.py) contains the part specification, calibration data, arm solver and sequence.
* [Simulation](isaac_laminate.py) creates the scene, drives the parts, samples their state and records RGB frames.
* [Arm export](../tools/export_g1_arm.py) extracts neutral geometry and joint axes from MuJoCo Menagerie revision da76818e269b82289eba39808e2fb91d679d6994, under [Unitree's license](Unitree-LICENSE.txt). The derived USD and NumPy data are included.
* [Audit](../tools/audit_laminate.py) checks saved samples independently. Each row stores the stock name, phase, seven joint angles in radians, cup point in meters, held part index or null, and the measured centers of the three layers.

Run the offline trajectory tests with NumPy and SciPy. To run in a configured Isaac Sim 4.5 Python environment with imageio-ffmpeg and Pillow installed, choose a fresh output folder.

```bash
python -m unittest discover -s tests -p test_laminate.py
USK_OUTPUT=build/pad python isaac/isaac_laminate.py
python tools/audit_laminate.py build/pad
```

## Observed cloud run

On 2026-12-14 Google Colab allocated a Tesla T4 with driver 580.82.07.
The isolated environment ran Isaac Sim 4.5.0.0 with RayTracedLighting and Vulkan.
Run 8 produced 3,180 steps, 530 RGB frames (800 × 448 at 20 fps) and passed
the 2 mm placement test. The separate cloud audit reported a maximum final
center error of 0.0008135552238668011 mm. That value reflects ideal joint and
fixture constraints and floating-point behavior, not achievable hardware accuracy.
Earlier trials exposed a joint frame scale error and loss of contact under a
velocity servo. The successful run used a moving PhysX joint.

The archive was verified in Colab. A local copy of the recording has not been confirmed.
Archive SHA-256 for USK-RTX-trial8.zip

`8d8d0b1051d3097b7ff930dc2b4c6773224396e8e5c6c13b5a48820d3bebde4e`

The cleaned notebook pins the successful source revision. Its cells were syntax
checked locally. The live run used the equivalent steps during interactive debugging.
