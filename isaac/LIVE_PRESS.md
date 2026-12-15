# G1 live press lab

[Watch the screen recording](../exam/live_press/G1-live.mp4) or launch the interactive experiment on a local machine with OpenGL. The simulation runs locally in MuJoCo. No cloud account, API key or NVIDIA GPU is involved.

Use Python 3.11 with the existing factory visualization packages (MuJoCo, NumPy, Pillow, imageio, imageio-ffmpeg). The renderer needs the Unitree G1 XML and mesh files in the project's existing MuJoCo Menagerie checkout. The tested revision is `da76818e269b82289eba39808e2fb91d679d6994`. For a new checkout only, from the repository root, run

```sh
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git mujoco/mujoco_menagerie
git -C mujoco/mujoco_menagerie sparse-checkout set unitree_g1
git -C mujoco/mujoco_menagerie checkout da76818e269b82289eba39808e2fb91d679d6994
```

Run `python3.11 -B tools/live_press_server.py --open` or double-click [Start_G1.command](../demo/Start_G1.command) on a configured Mac. The server binds to 127.0.0.1 on port 8765. All tabs share the same in-memory session. Closing a tab leaves the server running. Stop it with Ctrl+C in the launching terminal. Export data before resetting or stopping.

## Present the experiment

1. **Run live experiment** compares a fixed elbow command, a height-feedback teacher and frozen recall on a stiff insert, then on a softer insert. Look for errors with opposite signs. Change camera during the press to inspect the contact.
2. Part C receives only the fixed command and recall trials. Neither can write memory. Compare both errors even when both pass.
3. Let a viewer choose a part with the sliders or Random. **Test only** keeps memory frozen. **Teach & verify** adds one supervised trial between the controls. The experiment resets the physical state between trials.
4. For an abstention, reset memory, teach only the stiff part and test the soft one. With insufficient support, the arm releases after probing without applying a recalled command.
5. **Export data** saves the current model and every completed trial, including RBF activations, weights and time series. Trace columns are milliseconds, elbow radians, cap height in mm and actuator target radians. The table shows up to eight recent trials.

## What changes online

A fixture fixes every joint except the G1 right elbow. Each part is a cap on a vertical slide with a linear spring, damping and friction. The same probing motion runs for one second. The ideal gauge reads the height above the fixture. The model input is the measured height offset from 64 mm divided by 2.45 mm. No mass, travel, stiffness, preset label or target command is passed into prediction.

The teacher adjusts the target every 10 ms for 900 ms using positive height error. A stable, released cap within 0.5 mm of 60 mm supplies one example to the existing growing Gaussian RBF TaskMemory. Recall selects one elbow target from the probe and keeps it through the press until the common retraction ramp. Low-level position control stays enabled. A pass additionally requires a final elbow angle below −0.15 radians and less than 0.2 mm peak-to-peak motion across the last ten samples. Graphics mirror live angle and height measurements. Presentation meshes have no effect on the simulation.

## Paired controls

```sh
python3.11 -B -m unittest discover -s tests -p 'test_live_press.py'
python3.11 -B tools/benchmark_live_press.py --seed 500 --out build/live-press.json
```

The benchmark draws 100 distinct integer triples uniformly within 200–700 g, 10–30 mm travel and 240–520 N/m, excluding the three demonstration presets. Each controller gets the same probe on a fresh copy. A straight line through the two measured teaching pairs is an additional control. Mean absolute error excludes abstentions. Every abstention counts against the total pass rate.

| Controller | Passed | Abstained | Mean absolute error |
| --- | ---: | ---: | ---: |
| Fixed 13 mrad | 57/100 | 0 | 0.524 mm |
| Two-point linear calibration | 100/100 | 0 | 0.115 mm |
| Frozen TaskMemory | 100/100 | 0 | 0.115 mm |

Measured using MuJoCo 3.12.0 on macOS. These results demonstrate online acquisition of a scalar calibration in a deterministic simulator. The linear control performs equally well by pass rate. The experiment does not establish superiority over simple calibration, autonomous discovery of a task, whole-body control, or performance on real hardware. The [Isaac Sim assembly](LAMINATE.md) is a separate experiment.
