# Publication package

Three focused papers (decision: split, per the independent technical review — a
single "universal kernel" paper invites overclaim rejection):

| | File | Target venues | Status |
|---|---|---|---|
| A | `paper_A_controls.tex` | IEEE L-CSS / ACC / CDC | full draft, real N=50 numbers |
| B | `paper_B_learning.tex` | ICRA/IROS (workshop first) | full draft, real N=50 numbers |
| C | `paper_C_structure.tex` | ICRA/IROS (flagship) | full draft, real gate numbers (SD1-SD3) |

Paper C is the flagship: kinematic structure discovery from one wrist IMU +
encoders (no CAD, no per-robot code), the servo-flex bootstrap, the generated
spatial regressor, and the gravity-contract damage tripwire with localization
(gates D1-D2, P1-P2, S-A/S-B in the MuJoCo battery).

Supporting material:
- `related_work.md` — verified citations (IMOP, TReF-6, ManiLong-Shot, Slotine–Li, safe-adaptive 2024-26, VSA surveys) + honest comparison table
- `notation.md` — unified notation across both papers
- `stats/full_run_n50.txt`, `stats/results.csv` — multi-seed statistics (regenerate: `clang++ -std=c++20 -O2 -Iinclude tools/paper_stats.cpp -o build/paper_stats && ./build/paper_stats 50`)

Both drafts include: scope stated in the intro (sim-only, rigid-body, scripted
demos), Reproducibility section (bit-exact replay = the project's real asset),
Limitations section, and the AI-usage disclosure statement (required by most
venues; check the specific venue's current policy wording before submission).

Submission checklist:
- [ ] compile with the venue's template (IEEEtran conference for A; check year)
- [ ] venue-specific AI-disclosure wording
- [ ] ORCID + independent-researcher affiliation fields
- [ ] arXiv preprint first for B (workshop feedback before main-track)
- [ ] matched-task IMOP reproduction (open code) — strengthens Table 1 of B
