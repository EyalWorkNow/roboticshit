"""Loopback-only viewer. Keep MuJoCo's OpenGL context on the main thread."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
import time
import webbrowser

import mujoco as mj
from PIL import Image

from g1_factory_video import ROOT, presentation_scene
from physx_video import factory
from live_press import Session, TICKS


def studio(world, assets, shape, base, cap):
    # Preserve native MuJoCo coordinates instead of the USD display offsets.
    punch = world.find(".//geom[@name='punch']")
    origin, tip = base.get("pos"), punch.get("pos")
    factory(world, assets, shape, base, cap)
    base.set("pos", origin)
    punch.set("pos", tip)


class Camera:
    def __init__(self):
        self.model, self.origin = presentation_scene(studio)
        self.data = mj.MjData(self.model)
        self.camera = mj.MjvCamera()
        self.renderer = mj.Renderer(self.model, height=680, width=880)

    def image(self, pose, detail):
        angle, height = pose
        self.data.joint("right_elbow_joint").qpos[0] = angle
        self.data.joint("slide").qpos[0] = (height - 60) / 1000
        mj.mj_forward(self.model, self.data)
        x, y, z = self.origin
        if abs((self.data.geom("lid").xpos[2] + .008 - z) * 1000 - height) > 1e-6:
            raise RuntimeError("Display and press height disagree")
        cam = self.camera
        cam.lookat[:] = (x, y, z + .074) if detail else (.139, -.055, .982)
        cam.distance, cam.azimuth, cam.elevation = (.39, 117, -11) if detail else (1.36, 125, -10)
        self.renderer.update_scene(self.data, camera=cam)
        out = BytesIO()
        Image.fromarray(self.renderer.render()).save(out, "JPEG", quality=89)
        return base64.b64encode(out.getvalue()).decode("ascii")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        server = self.server
        if self.headers.get("Host") != server.host:
            return self.send_error(403)
        if self.path == "/":
            return self.send_body((ROOT / self.server.page).read_bytes(), "text/html; charset=utf-8")
        if self.path == "/state":
            return self.send_body(server.frame)
        if self.path == "/results.json":
            with server.lock:
                body = json.dumps(server.session.snapshot(full=True), allow_nan=False).encode()
            return self.send_body(body)
        self.send_error(404)

    def do_POST(self):
        server = self.server
        if (self.path != "/control" or self.headers.get("Origin") != server.url
                or self.headers.get("Host") != server.host or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected an object")
            action = payload.get("action")
            with server.lock:
                if action == "camera":
                    server.detail = not server.detail
                else:
                    server.session.start(action, payload.get("part"))
                server.dirty.set()
        except ValueError as exc:
            return self.send_body(json.dumps({"error": str(exc)}).encode(), status=400)
        self.send_body(b'{}')


def serve(port, launch):
    run_viewer(port, launch, Session(), Camera(), "demo/live_press.html", lambda trial: trial.tick == TICKS)


def run_viewer(port, launch, session, camera, page, finished):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.page = page
        server.session = session
        server.host = f"127.0.0.1:{server.server_port}"
        server.url = "http://" + server.host
        server.lock = threading.Lock()
        server.detail = False
        server.dirty = threading.Event()
        server.dirty.set()
        started = False
        next_tick = 0.
        try:
            while True:
                if not session.running and not server.dirty.wait(.25):
                    continue
                with server.lock:
                    server.dirty.clear()
                    now = time.monotonic()
                    if session.running:
                        if session.trial.tick == 0:
                            next_tick = now
                        while now >= next_tick:
                            session.step()
                            next_tick += .01
                            if finished(session.trial):
                                next_tick = now + .8
                                break
                    state = session.snapshot()
                    detail = server.detail
                state["detail"] = detail
                state["image"] = camera.image(state["pose"], detail)
                server.frame = json.dumps(state, allow_nan=False).encode()
                if not started:
                    threading.Thread(target=server.serve_forever, daemon=True).start()
                    started = True
                    print(server.url, flush=True)
                    if launch:
                        webbrowser.open(server.url)
                time.sleep(max(.001, .04 - (time.monotonic() - now)))
        except KeyboardInterrupt:
            pass
        finally:
            if started:
                server.shutdown()
            camera.renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    serve(args.port, args.open)
