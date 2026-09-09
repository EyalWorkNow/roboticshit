#!/usr/bin/env python3
"""Generative skill-chain world with injectable perturbations.

A controlled stand-in for the physical mission, built so that (a) the
true chain-success probability p_true is knowable by large Monte-Carlo,
and (b) every perturbation the audit named can be switched on exactly.
Parameters are seeded from the humanoid lab's measured behaviour:
per-skill success ~0.6-0.95, an LSTM-style hidden integrator that shifts
success (the memory effect we actually observed), courts with
false-positive/negative rates, Y-gated control flow, conditioning
amplification via a poison-mass branch (the Issue-2 counterexample made
physical), certified re-anchoring as contraction, and an abrupt drift
change-point.

An episode of a length-L chain returns per-stage (T, Y) and the gated
outcome. Deployment uses renewal entries; certification streams reuse
the same generator, so p_true is exactly what the certificate targets.
"""
import numpy as np

# per-skill nominal success (seeded from measured q_k of the mission)
Q_BASE = np.array([0.97, 0.93, 0.9, 0.88, 0.92, 0.86, 0.9, 0.89, 0.91,
                   0.87, 0.93, 0.9, 0.88, 0.9, 0.92, 0.86, 0.9, 0.89,
                   0.91, 0.9])
# how strongly each skill kicks the hidden integrator
H_KICK = np.array([0.0, 0.15, 0.1, 0.25, 0.05, 0.2, 0.1, 0.15, 0.1,
                   0.2, 0.05, 0.15, 0.1, 0.2, 0.05, 0.2, 0.1, 0.15,
                   0.1, 0.2])


class World:
    def __init__(self, L, cfg=None, seed=0):
        self.L = L
        self.rng = np.random.default_rng(seed)
        c = dict(
            hidden_state=False,   # LSTM-style memory shifts success
            reloc=False,          # object relocation biases entry
            friction=False,       # global success multiplier drop
            sensor_bias=False,    # shifts court threshold -> more FN
            court_fp=0.0,         # subtle court false-positive rate
            poison=0.0,           # mass that Y-passes but exits bad
            reanchor=False,       # certified stagewise reset (contraction)
            reanchor_fidelity=1.0,  # 1.0 = perfect reset; <1 leaks
            drift_at=None,        # change-point episode index
            drift_dq=0.0,         # abrupt success drop after change-point
            q_scale=1.0,          # global success multiplier (sets p_true)
        )
        if cfg:
            c.update(cfg)
        self.cfg = c
        self._t = 0               # episode counter (for drift)

    # true per-stage success given alignment a, hidden h, contamination
    def _p_succ(self, k, a, h, contaminated):
        q = Q_BASE[k] * self.cfg["q_scale"]
        if self.cfg["friction"]:
            q *= 0.85
        # alignment basin: entering off-nominal lowers success
        q *= np.exp(-(a / 0.6) ** 2)
        # hidden integrator: when |h| large, some skills collapse
        if self.cfg["hidden_state"]:
            q *= np.exp(-max(0.0, abs(h) - 0.6) ** 2 / 0.15)
        if contaminated:
            q *= 0.15             # poison branch: usually truly fails
        # drift
        if self.cfg["drift_at"] is not None and self._t >= self.cfg["drift_at"]:
            q -= self.cfg["drift_dq"]
        return float(np.clip(q, 0.0, 1.0))

    def _court(self, k, T, h, contaminated):
        a = self.cfg["court_fp"]
        b = 0.03                              # base false-negative
        if self.cfg["sensor_bias"]:
            b += 0.1                          # bias -> more misses
        if contaminated:
            a = max(a, 0.85)                  # poison Y-passes (subtle FP)
        if T:
            return self.rng.random() > b       # Y=1 unless FN
        return self.rng.random() < a           # Y=1 iff FP

    def episode(self):
        """Run one renewal episode of the length-L chain.
        Returns dict with per-stage T, Y arrays and gated flags."""
        self._t += 1
        Ts = np.zeros(self.L, dtype=bool)
        Ys = np.zeros(self.L, dtype=bool)
        reached = np.zeros(self.L, dtype=bool)
        # renewal entry
        a = self.rng.normal(0, 0.1)
        if self.cfg["reloc"]:
            a += self.rng.choice([-0.35, 0.35])   # relocated object bias
        h = 0.0
        contaminated = self.rng.random() < self.cfg["poison"]
        for k in range(self.L):
            reached[k] = True
            p = self._p_succ(k, a, h, contaminated)
            T = self.rng.random() < p
            Y = self._court(k, T, h, contaminated)
            Ts[k], Ys[k] = T, Y
            if not Y:
                break                           # Y-gated stop
            # exit -> next entry. success-conditioning already applied
            # via the fact we continue only on Y-pass.
            if self.cfg["reanchor"]:
                f = self.cfg["reanchor_fidelity"]
                a = f * self.rng.normal(0, 0.1) + (1 - f) * (a + 0.1)
                h *= (1 - f)                     # reset integrator
                if contaminated and self.rng.random() < f:
                    contaminated = False         # reset clears poison
            else:
                a = a + self.rng.normal(0, 0.15)  # carryover: amplifies
                h += H_KICK[k] if self.cfg["hidden_state"] else 0.0
        return dict(T=Ts, Y=Ys, reached=reached,
                    Ychain=bool(Ys[:self.L].all() and Ys.all()),
                    Tchain=bool(Ts.all()))

    def p_true(self, N=200_000):
        """Ground-truth P(T-chain) under deployment, by large MC.
        (Patch 4: sim gives exact labels, still a sampling estimate — we
        take N huge so its own error is negligible for the coverage test.)"""
        s = 0
        for _ in range(N):
            s += self.episode()["Tchain"]
        return s / N
