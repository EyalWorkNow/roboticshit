# Demos — in-browser ports of the C++ reference

No build needed. Either serve locally:

```sh
python3 demo/serve.py     # -> http://localhost:8600/usk_lab.html
```

or open any page directly in a modern browser (double-click works too).

- **`usk_lab.html`** — start here: both labs in one page with a top switcher
  (both keep simulating while hidden). Regenerated from the two pages below by
  `python3 demo/build_hub.py`.
- `usk_arena3d.html` — 3-D arm arena: click-select inspector, physics presets,
  4-finger grasp, skill memory ("cognitive retrieval"), multi-carry,
  self-practice, honest halts + resume.
- `usk_walker.html` — terrain walker: paint hills/ice/grip, flood with water,
  plant goal flags; μ̂ and ĉ_w identified through the feet; 🧭 PATROL =
  autonomous exploration; terrain-memory band above the ground.
- `usk_physics_gauntlet.html` — 2-D lab: variable-physics gauntlet, CHAOS
  mode, and teach-by-dragging (drag one demonstration → compiled program →
  replay in a relocated scene).

These pages are declared **ports** of the audited C++ core — the CI-gated
numbers live in `tests/`; the pages are for exploring the behavior live.

Known browser notes: a hidden tab freezes rendering (the sim continues on
wall-clock and catches up — up to a full minute of credit, matching Chrome's
intensive timer throttling); cosmetic Hebrew mojibake under bare
`python3 -m http.server` is a missing-charset artifact — `serve.py` sets it.
