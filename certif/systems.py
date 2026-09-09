#!/usr/bin/env python3
"""The four systems under comparison.

A. raw episode memory      — store full-chain outcomes, predict by frequency
B. option/skill graph      — per-edge point success rate, naive min-gate
C. option-PSR (uncertified) — point product of stagewise conditionals + gamma
D. certified interface      — same point predictor PLUS anytime lower bound
                             on physical chain success (Y-gated CS x gamma CS),
                             certified re-anchoring, abstention

All four expose:
  observe(ep)  — consume one certification/deployment episode
  p_hat        — point prediction of P(T-chain)   (for Brier/log-loss)
  licensed(p_req) — does the system authorise execution at requirement p_req?
D additionally exposes p_lo (anytime lower bound on P(T-chain)).

Patch 3: 'licensed' for D means p_lo >= p_req; for C means p_hat >= p_req.
Patch 4: gamma is estimated with its own confidence sequence, never taken
as exact even though sim labels T perfectly.
"""
import numpy as np
from cs import LowerCS, abs_diff_upper


class RawMemory:
    def __init__(self, L, **_):
        self.L = L
        self.succ = 0
        self.n = 0

    def observe(self, ep):
        self.n += 1
        self.succ += ep["Tchain"]

    @property
    def p_hat(self):
        return self.succ / self.n if self.n else 0.0

    def licensed(self, p_req):
        return self.n >= 30 and self.p_hat >= p_req

    def memory_cells(self):
        return self.n                      # linear in experience


class OptionGraph:
    """Per-edge point success on the Y-gated stream; naive gate ignores
    conditioning (min edge rate). Bounded memory: O(L)."""
    def __init__(self, L, **_):
        self.L = L
        self.s = np.zeros(L)
        self.n = np.zeros(L)

    def observe(self, ep):
        for k in range(self.L):
            if ep["reached"][k]:
                self.n[k] += 1
                self.s[k] += ep["Y"][k]

    def _q(self):
        return np.where(self.n > 0, self.s / np.maximum(self.n, 1), 0.0)

    @property
    def p_hat(self):
        return float(np.prod(self._q()))

    def licensed(self, p_req):
        q = self._q()
        return (self.n.min() >= 20) and (q.min() >= p_req ** (1 / self.L))

    def memory_cells(self):
        return self.L


class OptionPSR:
    """Uncertified predictive baseline: point product of Y-gated
    stagewise conditionals times a point gamma estimate. Good POINT
    predictions, no coverage guarantee -> licenses on p_hat >= p_req."""
    def __init__(self, L, **_):
        self.L = L
        self.s = np.zeros(L)
        self.n = np.zeros(L)
        self.gs = 0
        self.gn = 0

    def observe(self, ep):
        for k in range(self.L):
            if ep["reached"][k]:
                self.n[k] += 1
                self.s[k] += ep["Y"][k]
        if ep["Ychain"]:
            self.gn += 1
            self.gs += ep["Tchain"]

    def _q(self):
        return np.where(self.n > 0, self.s / np.maximum(self.n, 1), 0.0)

    @property
    def _gamma(self):
        return self.gs / self.gn if self.gn else 0.0

    @property
    def p_hat(self):
        return float(np.prod(self._q()) * self._gamma)

    def licensed(self, p_req):
        return (self.n.min() >= 20 and self.gn >= 10
                and self.p_hat >= p_req)

    def memory_cells(self):
        return self.L + 1


class MinimalE2E:
    """Baseline E: the critical ablation. Same POINT predictor as C/D
    (stagewise product x gamma), but the license rests on a single
    anytime-valid lower CS placed DIRECTLY on end-to-end mission success.
    No state merging, no adapter equivalence certificates, no stagewise
    composition certificates, no dependency DAG beyond restarting the
    end-to-end CS. Its whole purpose: measure how much of D's benefit is
    just 'put a valid lower bound on mission success'."""
    def __init__(self, L, delta=0.1, **_):
        self.L = L
        self.e2e = LowerCS(delta)
        self.s = np.zeros(L); self.n = np.zeros(L)
        self.gs = 0; self.gn = 0

    def observe(self, ep, ref_ep=None):
        self.e2e.push(bool(ep["Tchain"]))
        for k in range(self.L):
            if ep["reached"][k]:
                self.n[k] += 1; self.s[k] += ep["Y"][k]
        if ep["Ychain"]:
            self.gn += 1; self.gs += ep["Tchain"]

    @property
    def p_lo(self):
        return self.e2e.bound

    @property
    def p_hat(self):
        q = np.where(self.n > 0, self.s / np.maximum(self.n, 1), 0.0)
        g = self.gs / self.gn if self.gn else 0.0
        return float(np.prod(q) * g)

    def licensed(self, p_req):
        return self.p_lo >= p_req

    def memory_cells(self):
        return self.L + 1


class Certified:
    """Certified interface: anytime LOWER bound on P(T-chain) =
    (prod_k q_k^Y lower) * gamma_lower, union risk across stages+gamma.
    Re-anchoring (Patch 2): a stage is USED only while an anytime upper
    bound on its adapter-vs-reference predictive distance stays <= eta;
    else the certificate abstains. Licenses iff p_lo >= p_req."""
    def __init__(self, L, delta=0.1, eta=0.15, reanchor_stages=None, **_):
        self.L = L
        self.delta = delta
        self.eta = eta
        # PRIMARY certificate: a single end-to-end lower CS on mission
        # success T-chain. A product of per-stage lower bounds compounds
        # to ~0 for long chains (multiplicative conservatism, measured);
        # the direct end-to-end bound dominates and carries the full
        # risk delta on ONE claim. In sim every episode is audited (T
        # free); on hardware this needs full-mission audits (expensive
        # but exactly what the theory's 'certify final success directly'
        # option requires).
        self.e2e = LowerCS(delta)
        # SECONDARY (diagnostic only, not risk-bearing for the license):
        # stagewise Y-gated conditionals + gamma, for credit assignment.
        dk = delta / (L + 1)
        self.qcs = [LowerCS(dk) for _ in range(L)]
        self.gcs = LowerCS(dk)
        self.qhat_s = np.zeros(L); self.qhat_n = np.zeros(L)
        self.ghat_s = 0; self.ghat_n = 0
        # re-anchoring equivalence monitors (Patch 2)
        self.reanchor = set(reanchor_stages or [])
        self.remon = {k: abs_diff_upper(0.1) for k in self.reanchor}
        self.re_licensed = {k: len(self.reanchor) == 0 for k in self.reanchor}

    def observe(self, ep, ref_ep=None):
        self.e2e.push(bool(ep["Tchain"]))          # end-to-end certificate
        for k in range(self.L):
            if ep["reached"][k]:
                y = bool(ep["Y"][k])
                self.qcs[k].push(y)
                self.qhat_n[k] += 1; self.qhat_s[k] += y
                if (k in self.reanchor and ref_ep is not None
                        and ref_ep["reached"][k]):
                    u = self.remon[k].push(y, bool(ref_ep["Y"][k]))
                    # licensed once we have positive evidence U <= eta
                    self.re_licensed[k] = (u <= self.eta)
        if ep["Ychain"]:
            t = bool(ep["Tchain"])
            self.gcs.push(t)
            self.ghat_n += 1; self.ghat_s += t

    @property
    def p_lo(self):
        # abstain if any re-anchored stage fails equivalence certification
        if not all(self.re_licensed.get(k, True) for k in self.reanchor):
            return 0.0
        return self.e2e.bound                       # end-to-end drives it

    @property
    def p_lo_chain(self):
        """Diagnostic: stagewise product lower bound (multiplicatively
        conservative — kept for credit assignment, not for licensing)."""
        qlo = np.array([c.bound for c in self.qcs])
        return float(np.prod(qlo) * self.gcs.bound)

    @property
    def p_hat(self):
        q = np.where(self.qhat_n > 0, self.qhat_s / np.maximum(self.qhat_n, 1), 0.0)
        g = self.ghat_s / self.ghat_n if self.ghat_n else 0.0
        return float(np.prod(q) * g)

    def licensed(self, p_req):
        return self.p_lo >= p_req

    def memory_cells(self):
        return self.L + 1                      # bounded, independent of n
