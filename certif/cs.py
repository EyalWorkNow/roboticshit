#!/usr/bin/env python3
"""Anytime-valid confidence sequences (betting martingale, Ville).

Numpy only. The load-bearing statistics of the certified system: a
one-sided lower confidence sequence on a Bernoulli mean that is valid
UNIFORMLY over all times / stopping rules (so optional stopping and
continual practice do not inflate error).

Construction (Waudby-Smith & Ramdas style, minimal): for each candidate
mean m on a grid, maintain wealth K_t(m) = mixture over a small set of
non-negative bets lambda of  prod_i (1 + lambda*(Y_i - m)).  Under the
hypothesis "true mean = m" each factor has conditional expectation 1, so
K_t(m) is a non-negative martingale with K_0 = 1; by Ville,
P(sup_t K_t(m) >= 1/delta) <= delta.  The running lower bound is
  L_t = max{ m in grid : K_t(m) >= 1/delta }.
Validity: p_true < L_t requires K_t(p_true) >= 1/delta, an event of
probability <= delta at the single point m = p_true.

The self-test at the bottom is the FIRST gate of the whole project: if
empirical simultaneous coverage on plain Bernoulli is below nominal,
the mathematics is wrong and nothing downstream is trustworthy.
"""
import numpy as np

_MGRID = np.linspace(0.0, 1.0, 101)          # candidate means
_LAMS = np.array([0.25, 0.5, 1.0, 2.0, 4.0])  # bet aggressiveness


def _lam_caps(m):
    # keep every factor 1 + lam*(y-m) > 0 for y in {0,1}: lam < 1/m
    return 0.9 / np.maximum(m, 1e-6)


class LowerCS:
    """Streaming one-sided lower confidence sequence on a Bernoulli mean.

    push(y) per observation; .bound is the current anytime lower bound.
    Valid at level delta uniformly over time."""

    def __init__(self, delta, mgrid=_MGRID):
        self.delta = delta
        self.m = mgrid
        self.thresh = 1.0 / delta
        # wealth per (mean, lambda); mixture is the row-mean over lambdas
        caps = _lam_caps(self.m)[:, None]
        self.lam = np.minimum(_LAMS[None, :], caps)      # (M, L)
        self.K = np.ones((len(self.m), len(_LAMS)))
        self.n = 0
        self.bound = 0.0

    def push(self, y):
        self.n += 1
        factor = 1.0 + self.lam * (y - self.m[:, None])   # (M, L)
        factor = np.maximum(factor, 1e-12)
        self.K *= factor
        wealth = self.K.mean(axis=1)                      # mixture over lam
        rejected = wealth >= self.thresh                  # means proven < p
        self.bound = float(self.m[rejected].max()) if rejected.any() else 0.0
        return self.bound


class UpperCS:
    """One-sided UPPER confidence sequence: upper(Y) = 1 - lower(1 - Y)."""

    def __init__(self, delta, mgrid=_MGRID):
        self._lo = LowerCS(delta, mgrid)
        self.bound = 1.0
        self.n = 0

    def push(self, y):
        self._lo.push(1 - y)
        self.n = self._lo.n
        self.bound = 1.0 - self._lo.bound
        return self.bound


def abs_diff_upper(delta):
    """Anytime UPPER bound on |p_A - p_B| from paired streams, for the
    re-anchoring equivalence test (Patch 2). Returns an object with
    push(yA, yB) -> current upper bound on |p_A - p_B|."""
    class _D:
        def __init__(self):
            self.Aup, self.Alo = UpperCS(delta / 2), LowerCS(delta / 2)
            self.Bup, self.Blo = UpperCS(delta / 2), LowerCS(delta / 2)
            self.bound = 1.0

        def push(self, yA, yB):
            self.Aup.push(yA); self.Alo.push(yA)
            self.Bup.push(yB); self.Blo.push(yB)
            d1 = self.Aup.bound - self.Blo.bound
            d2 = self.Bup.bound - self.Alo.bound
            self.bound = float(max(0.0, d1, d2))
            return self.bound
    return _D()


# ----------------------------------------------------------------- self-test
def _selftest(R=2000, n=400, delta=0.1, seed=0):
    """Simultaneous coverage on plain Bernoulli. Must be >= 1 - delta
    within Monte-Carlo error, for a range of true means."""
    rng = np.random.default_rng(seed)
    print(f"CS self-test: R={R} worlds, n={n}, delta={delta}")
    ok = True
    for p in [0.2, 0.5, 0.8, 0.95]:
        breaches = 0
        widths = []
        for _ in range(R):
            cs = LowerCS(delta)
            ever = False
            Y = rng.random(n) < p
            for y in Y:
                b = cs.push(bool(y))
                if b > p + 1e-9:
                    ever = True
            breaches += ever
            widths.append(p - cs.bound)
        cov = 1 - breaches / R
        # Wilson 95% CI on coverage
        z = 1.96
        ph = cov
        half = z * np.sqrt(ph * (1 - ph) / R + z * z / (4 * R * R)) / (1 + z * z / R)
        lo = (ph + z * z / (2 * R) - half) / (1 + z * z / R)
        flag = "OK" if lo >= 1 - delta - 0.02 else "FAIL"
        ok &= (lo >= 1 - delta - 0.02)
        print(f"  p={p}: coverage {cov:.3f} (Wilson lo {lo:.3f}), "
              f"mean width {np.mean(widths):.3f}  [{flag}]")
    print("CS self-test:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    _selftest()
