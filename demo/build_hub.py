#!/usr/bin/env python3
"""Builds usk_lab.html — the switchable hub embedding both labs via srcdoc
iframes (full style/script isolation; both worlds keep simulating while
hidden because each sim is setInterval + wall-clock driven)."""
import html, pathlib, sys

d = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent
arena = (d / "usk_arena3d.html").read_text()
walker = (d / "usk_walker.html").read_text()

page = f"""<title>USK Robotics Lab</title>
<style>
  :root {{ --bg:#0e1116; --panel:#161b23; --ink:#e8edf4; --muted:#8b96a5;
          --acc:#5aa9e6; --line:#232a35; }}
  html,body {{ height:100%; margin:0; }}
  body {{ background:var(--bg); color:var(--ink); display:flex; flex-direction:column;
         font:14px/1.4 "IBM Plex Sans",system-ui,sans-serif; }}
  nav {{ display:flex; gap:8px; align-items:center; padding:8px 14px;
        background:var(--panel); border-bottom:1px solid var(--line); flex:0 0 auto; }}
  nav .brand {{ font-weight:600; letter-spacing:.04em; margin-right:10px; }}
  nav button {{ font:inherit; color:var(--muted); background:none; border:1px solid var(--line);
               border-radius:8px; padding:6px 14px; cursor:pointer; }}
  nav button[aria-pressed="true"] {{ color:var(--ink); border-color:var(--acc);
                                    background:rgba(90,169,230,.12); }}
  nav .hint {{ margin-left:auto; color:var(--muted); font-size:12px; }}
  iframe {{ border:0; width:100%; flex:1 1 auto; }}
  iframe[hidden] {{ display:none; }}
</style>
<nav>
  <span class="brand">USK LAB</span>
  <button id="b_arm" aria-pressed="true">🤖 ARM ARENA 3D</button>
  <button id="b_walk" aria-pressed="false">🚶 TERRAIN WALKER</button>
  <span class="hint">both worlds keep running while hidden — switch any time</span>
</nav>
<iframe id="f_arm" title="USK Arena 3D" srcdoc="{html.escape(arena)}"></iframe>
<iframe id="f_walk" title="USK Walker" srcdoc="{html.escape(walker)}" hidden></iframe>
<script>
  const ba=document.getElementById('b_arm'), bw=document.getElementById('b_walk'),
        fa=document.getElementById('f_arm'), fw=document.getElementById('f_walk');
  function pick(arm) {{
    ba.setAttribute('aria-pressed', arm); bw.setAttribute('aria-pressed', !arm);
    fa.hidden = !arm; fw.hidden = arm;
    try {{ localStorage.setItem('usk_lab_view', arm ? 'arm' : 'walk'); }} catch (e) {{}}
  }}
  ba.onclick = () => pick(true);
  bw.onclick = () => pick(false);
  try {{ if (localStorage.getItem('usk_lab_view') === 'walk') pick(false); }} catch (e) {{}}
</script>
"""
out = d / "usk_lab.html"
out.write_text(page)
print(out, len(page), "bytes")
