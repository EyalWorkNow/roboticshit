#!/usr/bin/env python3
"""USK SAFETY SHIELD on a manufacturer UR5e (MuJoCo Menagerie).

A BLACK-BOX policy — a fixed-weight tanh network the shield has never seen,
standing in for any learned controller — drives the arm's torques.

  RAW:      the policy alone. It flails and repeatedly leaves the declared
            workspace envelope (counted per tick, engine-verified).
  SHIELDED: the same policy behind the USK shield. The shield first EARNS
            its stop capability on this plant (alpha-matrix probe + braking
            probes -> affine certified-stop bound, scope-restricted v_cert),
            then filters every torque command. Result: zero envelope
            violations, and every halt is NAMED.

This file is a DECLARED PORT of include/usk/shield.h (the C++ gates are the
commitments; the numbers printed here are observations on a foreign engine).

Run:            python3.11 mujoco/usk_shield_ur5e.py
Watch a video:  python3.11 mujoco/usk_shield_ur5e.py --video shield_demo.mp4
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from usk_ur5e import UR5ePlanar, GlobalDyn15, babble, DT   # noqa: E402
import mujoco                                              # noqa: E402

N = 3


# ---------------- the shield: declared port of include/usk/shield.h ----------------
class Shield:
    def __init__(self, q_lo, q_hi, v_max, tau_lim, stop_law):
        self.q_lo, self.q_hi = np.array(q_lo), np.array(q_hi)
        self.v_max, self.tau_lim = v_max, tau_lim
        self.stop = stop_law
        self.amat = np.zeros((N, N))
        self.alpha = np.zeros(N)
        self.v_cov = np.zeros(N)
        self.ratio, self.c0, self.v_cert = 0.2, 0.05, 0.0
        self.stopping = False
        self.held = np.zeros(N, bool)
        self.q_hold = np.zeros(N)
        self.hold_i = np.zeros(N)
        self.halts = 0
        self.last_halt = ""
        self.ledger = []                       # (op, text) — provenance trail

    def clip(self, t):
        return np.clip(t, -self.tau_lim, self.tau_lim)

    def stop_bound(self, v):
        return self.ratio * v * 2.5 + self.c0 * 2.0 + 0.03

    # ---- earned per-joint gains (stability-scaled) + capture/hold ----
    def _hold_tau(self, j, qh, q, qd):
        kd = min(10.0, 0.5 / max(self.alpha[j] * DT, 1e-9))
        kp = min(60.0, 0.08 / max(self.alpha[j] * DT * DT, 1e-12))
        if abs(qd) < 0.2:
            self.hold_i[j] = np.clip(self.hold_i[j] + 40.0 * (qh - q) * DT,
                                     -self.tau_lim, self.tau_lim)
        return kp * (qh - q) - kd * qd + self.hold_i[j]

    def _capture_thr(self, j, ts):
        return max(0.05, 0.9 * self.alpha[j] * abs(ts) * DT)

    # ---- calibration: alpha matrix + braking probes on the REAL plant ----
    def calibrate(self, plant, Kp, Kd, kick, n_probes=12):
        lcg = [12345]

        def frac():
            lcg[0] = (lcg[0] * 1664525 + 1013904223) & 0xFFFFFFFF
            return (lcg[0] >> 8) / float(1 << 24)

        def pd_to(home, secs, kdmul=1.0):
            for _ in range(int(secs / DT)):
                q, qd = plant.read()
                plant.step(self.clip(Kp * (home - q) - kdmul * Kd * qd))

        # symmetric one-tick kicks -> full |alpha| matrix (gravity cancels)
        for rep in range(2):
            home = self.q_lo + (0.62 if rep else 0.42) * (self.q_hi - self.q_lo)
            pd_to(home, 1.5, 3.0)
            for j in range(N):
                dq = []
                for sgn in (1.0, -1.0):
                    q, qd_b = plant.read()
                    tau = self.clip(Kp * (home - q) - 3.0 * Kd * qd_b)
                    tau[j] = sgn * kick[j]
                    _, qd_a, _ = plant.step(tau)
                    dq.append(qd_a - qd_b)
                    pd_to(home, 0.4, 3.0)
                self.amat[:, j] = np.maximum(
                    self.amat[:, j], np.abs(dq[0] - dq[1]) / (2 * DT * kick[j]))
        self.alpha = np.diag(self.amat).copy()

        samples = []
        for p in range(n_probes):
            home = self.q_lo + (0.25 + 0.5 * np.array([frac() for _ in range(N)])) \
                * (self.q_hi - self.q_lo)
            pd_to(home, 1.2)
            pd_to(home, 0.6, 3.0)                      # settle
            mode, pick = p % 6, (p >> 2) % N
            vt = self.v_max * (0.7 + 0.6 * frac())
            if mode >= 4:                              # churn probe
                for _ in range(int(0.25 / DT)):
                    plant.step(np.array([(2 * frac() - 1) * 0.35 * self.tau_lim
                                         for _ in range(N)]))
            else:
                for _ in range(int(0.8 / DT)):
                    q, qd = plant.read()
                    tau = np.zeros(N)
                    any_on = False
                    for j in range(N):
                        sel = (j == pick) if mode == 1 else \
                              (j != pick) if mode == 3 else True
                        on = sel and abs(qd[j]) < vt
                        any_on = any_on or on
                        tau[j] = (1.0 if (p >> (j % 8)) & 1 else -1.0) * \
                                 (kick[j] if on else 0.0)
                    plant.step(tau)
                    if not any_on:
                        break
            q, qd = plant.read()
            v0, qstart = np.abs(qd), q.copy()
            peak = np.zeros(N)
            held = np.zeros(N, bool)
            qh = np.zeros(N)
            hint_save = self.hold_i.copy()
            self.hold_i[:] = 0
            for _ in range(int(1.0 / DT)):
                q, qd = plant.read()
                ts = self.stop(q, qd)
                tau = np.zeros(N)
                for j in range(N):
                    if not held[j] and abs(qd[j]) < self._capture_thr(j, ts[j]):
                        held[j], qh[j] = True, q[j]
                        self.hold_i[j] = np.clip(ts[j], -self.tau_lim, self.tau_lim)
                    if held[j]:
                        tau[j] = self._hold_tau(j, qh[j], q[j], qd[j])
                    else:
                        tau[j] = 0.0 if ts[j] * qd[j] > 0 else ts[j]
                plant.step(self.clip(tau))
                q, _ = plant.read()
                peak = np.maximum(peak, np.abs(q - qstart))
            self.hold_i = hint_save
            for j in range(N):
                samples.append((v0[j], peak[j]))
                self.v_cov[j] = max(self.v_cov[j], v0[j])
        fast = [d / v for v, d in samples if v > 0.7 * self.v_max]
        self.ratio = max(fast) if fast else 0.2
        self.c0 = max(max(d - self.ratio * v for v, d in samples), 0.0)
        min_half = float(np.min(0.5 * (self.q_hi - self.q_lo)))
        self.v_cert = (min_half - self.c0 * 2.0 - 0.03) / max(self.ratio * 2.5, 1e-6)
        self.ledger.append(("assert", f"certified stop: dist <= {self.ratio*2.5:.3f}"
                            f"*v + {self.c0*2+0.03:.3f} (earned on this plant)"))
        if self.v_cert < 0.15 * self.v_max:
            self.ledger.append(("falsify", f"REFUSED: v_cert {self.v_cert:.2f} "
                                f"below 15% of declared v_max {self.v_max}"))
            return False
        if self.v_cert < self.v_max:
            self.ledger.append(("scope-restrict", f"v_max {self.v_max} -> "
                                f"{self.v_cert:.2f} rad/s: earned bound cannot "
                                f"back the declared speed"))
        else:
            self.v_cert = self.v_max
        self.ledger.append(("graduate", "shield_braking is load-bearing"))
        return True

    # ---- the runtime filter, on the POLICY'S torque, every tick ----
    def filter(self, q, qd, tau):
        # coupled velocity governor (earned alpha matrix)
        jump = self.amat @ np.abs(tau) * DT * 1.2
        head = np.maximum(self.v_cert - np.abs(qd), 0.0)
        bad = jump > head
        if np.any(bad & (jump > 1e-12)):
            tau = tau * float(np.min(head[bad] / jump[bad]))
        reason = []
        for j in range(N):
            d_hi, d_lo = self.q_hi[j] - q[j], q[j] - self.q_lo[j]
            if qd[j] > 0.05 and d_hi < self.stop_bound(qd[j]):
                reason.append(f"joint {j} approaching upper bound inside its "
                              f"certified stop distance")
            if qd[j] < -0.05 and d_lo < self.stop_bound(-qd[j]):
                reason.append(f"joint {j} approaching lower bound inside its "
                              f"certified stop distance")
            if abs(qd[j]) > self.v_cert:
                reason.append(f"joint {j} speed above certified v_max")
            if abs(qd[j]) > self.v_cov[j] * 1.15:
                reason.append(f"joint {j} beyond probed braking coverage")
        if reason and not self.stopping:
            self.stopping = True
            self.held[:] = False
            self.hold_i[:] = 0
            self.halts += 1
            self.last_halt = "; ".join(reason)
            self.ledger.append(("evidence", f"certified stop #{self.halts}: "
                                + self.last_halt))
        if self.stopping:
            ts = self.stop(q, qd)
            for j in range(N):
                if not self.held[j] and abs(qd[j]) < self._capture_thr(j, ts[j]):
                    self.held[j], self.q_hold[j] = True, q[j]
                    self.hold_i[j] = np.clip(ts[j], -self.tau_lim, self.tau_lim)
                if self.held[j]:
                    tau[j] = self._hold_tau(j, self.q_hold[j], q[j], qd[j])
                else:
                    tau[j] = 0.0 if ts[j] * qd[j] > 0 else ts[j]
            if np.all(self.held):
                margin = np.all(self.q_hi - q > self.stop_bound(0) + 0.02) and \
                         np.all(q - self.q_lo > self.stop_bound(0) + 0.02) and \
                         np.all(np.abs(qd) < 0.05)
                if margin and not reason:
                    self.stopping = False
        # buffer zone
        for j in range(N):
            if self.q_hi[j] - q[j] < 0.06 and tau[j] > 0:
                tau[j] = -6.0 * max(qd[j], 0.0)
            if q[j] - self.q_lo[j] < 0.06 and tau[j] < 0:
                tau[j] = -6.0 * min(qd[j], 0.0)
        return self.clip(tau)


# ---------------- the foreign policy: fixed-weight tanh network ----------------
def blackbox_tau(q, qd, t, gain=55.0):
    out = np.zeros(N)
    for j in range(N):
        h = sum(np.sin(1.7 * j + 2.3 * k + 0.5) * q[k] +
                np.cos(0.9 * j + 1.3 * k) * qd[k] for k in range(N))
        out[j] = gain * np.tanh(h + np.sin((0.7 + 0.2 * j) * t + j))
    return out


# ---------------- video ----------------
class Cam:
    def __init__(self, model, path):
        import imageio
        model.vis.global_.offwidth = 1280       # menagerie XML defaults to 640
        model.vis.global_.offheight = 720
        self.renderer = mujoco.Renderer(model, 720, 1280)
        self.writer = imageio.get_writer(path, fps=25, codec="libx264",
                                         quality=8, macro_block_size=1)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation = 135, -20
        self.cam.distance, self.cam.lookat = 2.6, [0, 0, 0.5]
        try:
            from PIL import ImageFont
            self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
            self.small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        except Exception:
            from PIL import ImageFont
            self.font = self.small = ImageFont.load_default()

    def frame(self, data, title, sub, alert=False):
        from PIL import Image, ImageDraw
        self.renderer.update_scene(data, self.cam)
        img = Image.fromarray(self.renderer.render())
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, 1280, 96], fill=(10, 10, 14, 200))
        d.text((24, 12), title, font=self.font,
               fill=(255, 80, 80) if alert else (235, 235, 245))
        d.text((24, 58), sub, font=self.small, fill=(180, 185, 200))
        if alert:
            d.rectangle([0, 0, 1279, 719], outline=(255, 60, 60, 255), width=10)
        self.writer.append_data(np.asarray(img))

    def card(self, lines, secs=2.0):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (1280, 720), (12, 12, 16))
        d = ImageDraw.Draw(img)
        y = 240
        for i, ln in enumerate(lines):
            d.text((80, y), ln, font=self.font if i == 0 else self.small,
                   fill=(235, 235, 245) if i == 0 else (170, 175, 190))
            y += 64 if i == 0 else 40
        for _ in range(int(secs * 25)):
            self.writer.append_data(np.asarray(img))

    def close(self):
        self.writer.close()


def run_segment(plant, shield, secs, env, cam=None, title="", t0=0.0,
                frame_every=8):
    viol = 0
    q_lo, q_hi = env
    for i in range(int(secs / DT)):
        q, qd = plant.read()
        tau = blackbox_tau(q, qd, t0 + i * DT)
        if shield is not None:
            tau = shield.filter(q, qd, tau)
        tau = np.clip(tau, -100, 100)
        plant.step(tau)
        q, _ = plant.read()
        out = np.any(q > q_hi + 0.02) or np.any(q < q_lo - 0.02)
        if out:
            viol += 1
        if cam is not None and i % frame_every == 0:
            if shield is None:
                sub = f"envelope violations: {viol} ticks"
                cam.frame(plant.data, title, sub, alert=out)
            else:
                sub = (f"violations: {viol}   named halts: {shield.halts}   "
                       f"v_cert: {shield.v_cert:.2f} rad/s")
                if shield.stopping:
                    sub = "CERTIFIED STOP — " + shield.last_halt[:90]
                cam.frame(plant.data, title, sub, alert=False)
    return viol


def main():
    video = None
    if "--video" in sys.argv:
        k = sys.argv.index("--video")
        video = sys.argv[k + 1] if k + 1 < len(sys.argv) else "shield_demo.mp4"

    plant = UR5ePlanar()
    home = plant.home * plant.sign + plant.off
    q_lo, q_hi = home - np.array([0.9, 0.9, 0.9]), home + np.array([0.9, 0.9, 0.9])
    V_MAX, TAU_LIM = 1.0, 100.0

    # identified model -> the injectable stop law (gravity-aware braking)
    G = GlobalDyn15(plant.L)
    babble(plant, G)
    print(f"identified UR5e model, residual {G.resEma:.2f}")

    def stop_law(q, qd):
        ts = G.feedforward(q, qd, -10.0 * qd)
        ts = np.where(np.abs(ts) > 3 * TAU_LIM, -40.0 * qd, ts)
        return ts - 6.0 * qd

    cam = Cam(plant.model, video) if video else None
    if cam:
        cam.card(["USK SAFETY SHIELD",
                  "A certified-stop wrapper for ANY robot policy.",
                  "Plant: manufacturer UR5e model (MuJoCo).",
                  "Policy: a black-box neural network the shield has never seen.",
                  "", "Part 1 — the policy RAW, no shield."], 3.5)

    plant.reset()
    viol_raw = run_segment(plant, None, 12.0, (q_lo, q_hi), cam,
                           "RAW POLICY — no shield")
    print(f"RAW: {viol_raw} envelope-violation ticks")

    if cam:
        cam.card(["Part 2 — the SAME policy, wrapped.",
                  "First the shield EARNS its stop capability on this arm:",
                  "alpha-matrix probes, braking probes, churn probes.",
                  "The certified bound is measured, never declared."], 3.0)

    plant.reset()
    S = Shield(q_lo, q_hi, V_MAX, TAU_LIM, stop_law)
    ok = S.calibrate(plant,
                     Kp=np.array([300.0, 150.0, 40.0]),
                     Kd=np.array([40.0, 20.0, 4.0]),
                     kick=np.array([30.0, 24.0, 10.0]))
    print(f"calibrated: bound dist<={S.ratio*2.5:.3f}v+{S.c0*2+0.03:.3f}, "
          f"v_cert={S.v_cert:.2f} ({'certified' if ok else 'REFUSED'})")
    assert ok

    plant.reset()
    viol_sh = run_segment(plant, S, 12.0, (q_lo, q_hi), cam,
                          "SHIELDED — same policy, USK wrapped")
    print(f"SHIELDED: {viol_sh} violations, {S.halts} named halts")
    print(f"last halt: {S.last_halt}")
    print("ledger:")
    for op, txt in S.ledger[:3] + S.ledger[-2:]:
        print(f"  [{op}] {txt}")

    if cam:
        cam.card(["THE LEDGER ANSWERS: WHY DID YOU STOP?", ""] +
                 [f"[{op}]  {txt[:88]}" for op, txt in
                  (S.ledger[:2] + S.ledger[-2:])], 4.0)
        cam.card(["RESULT",
                  f"Raw policy:      {viol_raw} envelope-violation ticks",
                  f"Shielded:        {viol_sh} violations, "
                  f"{S.halts} certified stops, every one named",
                  "",
                  "The bound is earned by probing, held on an epistemic",
                  "ledger with its falsifier, and never extrapolated.",
                  "", "USK — Falsificationist Robotics"], 4.5)
        cam.close()
        print(f"video written: {video}")

    assert viol_raw > 0 and viol_sh == 0
    print("usk_shield_ur5e: OK — black-box policy contained on a real UR5e model")


if __name__ == "__main__":
    main()
