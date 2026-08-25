#!/usr/bin/env python3
"""Local server for the USK demos: python3 demo/serve.py  ->  http://localhost:8600"""
import http.server, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
H = http.server.SimpleHTTPRequestHandler
H.extensions_map['.html'] = 'text/html; charset=utf-8'   # ponytail: fixes Hebrew mojibake
print("USK lab:    http://localhost:8600/usk_lab.html")
print("walker:     http://localhost:8600/usk_walker.html")
print("arena 3d:   http://localhost:8600/usk_arena3d.html")
print("2d gauntlet http://localhost:8600/usk_physics_gauntlet.html")
http.server.ThreadingHTTPServer(("127.0.0.1", 8600), H).serve_forever()
