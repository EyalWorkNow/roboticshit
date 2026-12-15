# One grasp to remember

[Watch a recorded interactive run](../exam/grip_lab/G1-grip.mp4) · [Inspect the trial table](../exam/grip_lab/paired.csv)

## Run locally

Use the same [Unitree G1 Menagerie checkout and OpenGL setup](LIVE_PRESS.md) as the press demo, with SciPy for the existing arm solver. Run `python3.11 -B tools/live_grip_server.py --open` from the repository root, or double-click [Start_Grip.command](../demo/Start_Grip.command) on a configured Mac. The viewer runs on 127.0.0.1 port 8766. Physics and rendering run locally. No external services are required.

**Run guided experiment** starts with empty memory. A fixed target of 1.80 N per jaw damages the light product and fails to lift the heavy one. Each product gets a single learning grasp on a new copy. The model then retrieves the two successful commands on fresh copies. The fixed controller never updates memory.

**Learn & verify** runs a single learning grasp and then a separate frozen trial if learning succeeds. **Recall only** makes no changes to the network. **Test fixed** tests the slider command. **Compare fixed vs memory** runs both policies on identical copies. Random draws the four controls independently, so some combinations have no feasible grip.

Try changing the surface while keeping size and weight constant. With empty memory, learn a 300 g, 54 mm package at friction 0.85 and damage limit 4.40 N. Set friction to 0.50. Recall abstains. Teach once, then switch back and recall the earlier grip. As a negative control, lower only the original damage limit to 1.55 N. This invisible change damages the product on recall.

The server shares memory between tabs and persists learned commands in `build/grip_lab/memory.json`. Trial history is session-only. Export before clearing memory or stopping the server. Closing the browser leaves the server running. Stop with Ctrl+C in its terminal. The Clear memory dialog removes the saved examples and the current session history.

## What the model learns

A scripted controller raises the gripper by 0.1 mm and increases the inward force by 0.05 N every 10 ms during the first grasp. It detects lift-off from an ideal height sensor reading over 0.3 mm. A 15% holding margin is added to the current command. No re-grasp or scene reset occurs within this search. The learned quantity is the successful force per jaw, without a claim of minimality.

The same initial sensing sequence runs for all methods. A simulated scale measures table contact load. An ideal width gauge reads the box dimension. A fixed 0.5 mm stroke at 0.18 N estimates friction from the median ratio of tangential to normal contact force. Neither the damage threshold nor the simulator friction parameter is supplied to the force policy.

The existing Gaussian RBF TaskMemory receives measured grams divided by 50, width in mm divided by 8 and measured friction divided by 0.10. Its output unit is 0.05 N. The program stores a new response only after an intact, stable delivery within 3 mm. It can refuse unsupported queries. Frozen recall uses a single prediction after sensing and skips the force search. The software does not learn the transfer route, the search algorithm or the damage threshold.

## Physics and scoring

MuJoCo simulates two sliding force-driven jaws and a free rigid package on a table with a 1 ms step. The carriage follows a prescribed trajectory. No joint attaches the package to the gripper. The displayed G1 uses seven right-arm joints and inverse kinematics to follow the tool. It has a fixed base and a custom parallel gripper. Body balance, arm torque limits and arm collisions are outside this experiment. This is separate from the Isaac Sim assembly.

Damage is an irreversible simulated event when the normal contact force on either jaw exceeds the configured limit continuously for 20 ms. It stops the attempt and turns the package red. The simulation has no fracture mechanics. Brief peaks above the limit are possible. The contact plot shows the higher of two readings sampled every 10 ms. The exported peak covers every physics step. Trace columns are time in ms, commanded force in N, left and right contact forces in N, lift in mm and lateral position in mm.

## Paired benchmark

```sh
python3.11 -B -m unittest discover -s tests -p 'test_fragile_grip.py'
python3.11 -B tools/benchmark_fragile_grip.py --seed 500 --out build/grip-report.json --csv build/grip-results.csv
```

The seeded test uses 36 products and 180 trials in MuJoCo 3.12.0. Each trial starts on a fresh copy. The damage limits are synthetic and deliberately allow a usable grip. They are set before testing to 1.35–1.55 times static friction demand plus 0.24 N, capped at 6.80 N. The sample spans 73–432 g, widths of 32–78 mm and friction coefficients of 0.52–0.88. Recall uses the same 36 specifications in shuffled order after saving and reloading the network. The benchmark checks that this pass leaves memory unchanged.

| Controller | Delivered intact | Slipped | Damaged |
| --- | ---: | ---: | ---: |
| Fixed 1.80 N | 7 | 21 | 8 |
| Scale with assumed friction 0.65 | 27 | 4 | 5 |
| Scale with measured friction | 36 | 0 | 0 |
| First grasp with lift-off search | 36 | 0 | 0 |
| Frozen RBF recall | 36 | 0 | 0 |

Both analytical controls divide the measured load by twice the respective friction coefficient and add 25%. All 36 stored commands were retrieved to within 1e-8 N. The mean simulated trial duration fell from 3.754 s during learning to 3.360 s on recall by omitting the search. The measured-friction formula also achieved full success. Results measure repeat acquisition and recall on deterministic copies. They establish neither superiority over this analytical controller nor reliability on new products or physical hardware.
