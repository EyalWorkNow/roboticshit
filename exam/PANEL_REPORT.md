# Seed-panel report (WP1 — certificates of distribution)

N = 30 requested, 30 completed, 0 crashed; delta = 0.05; scope: sensor-noise streams only.
Every member is bit-replayable: `USK_SEED=k USK_PANEL=1 python3.11 mujoco/usk_strawberry.py`.

| claim | successes | p-hat | Clopper-Pearson lower bound |
|---|---|---|---|
| binned>=1 | 19/30 | 0.63 | 0.47 |
| binned>=2 | 9/30 | 0.30 | 0.17 |
| grasps>=5 | 15/30 | 0.50 | 0.34 |
| stone_honest | 30/30 | 1.00 | 0.90 |
| v2_caught | 23/30 | 0.77 | 0.61 |
| v2_recovered | 22/30 | 0.73 | 0.57 |

Raw artifact: `exam/panel_results.json` (per-member metrics + seeds).
