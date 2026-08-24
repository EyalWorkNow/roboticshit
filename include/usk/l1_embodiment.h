#pragma once
// L1 Embodiment Self-Identification, host reference implementation (USK_SPEC.md §4-L1).
// Frequency-tagged multisine excitation -> per-actuator coherence attribution (Eq. 5.8),
// MI screening for nonlinear-only couplings, delay from cross-spectrum phase,
// RLS Jacobian (Eq. 5.6), dimensionality d_hat = numerical rank of J (Eq. 5.7).
// CUDA kernel versions of the hot pieces (Goertzel accum, batched RLS) land on the rig;
// this file is the golden reference they must match bit-for-bit in fixtures.
#include <cmath>
#include <complex>
#include <functional>
#include <vector>

namespace usk {

enum class ChanKind { Linear, Nonlinear, Unidentified };

struct L1Config {
  int window = 1024;       // DFT window length (ticks)
  int n_windows = 32;      // Welch averages
  double amp = 1.0;        // excitation amplitude
  // false-alarm rate for the coherence test; null: P(g2 > g) = (1-g)^(M-1),
  // so the threshold is 1 - alpha^(1/(M-1)) (Eq. 5.8's chi^2 test, exact form)
  double fa_alpha = 1e-6;
  double rank_rtol = 0.05; // singular-value relative tolerance for d_hat
  // private excitation bins per actuator; coprime-ish, harmonics non-colliding,
  // all << window/2 (band-limit prior P2)
  std::vector<int> bins = {5, 7, 9, 11, 13, 17, 19, 23, 25, 29, 31, 37};
};

struct L1Report {
  std::vector<ChanKind> kind;                 // per channel
  std::vector<std::vector<double>> coh;       // [chan][act] gamma^2
  std::vector<int> delay;                     // per channel, ticks (-1 if n/a)
  std::vector<std::vector<double>> J;         // rows = Linear channels order, cols = acts
  std::vector<int> jac_rows;                  // channel index per J row
  int d_hat = 0;
  std::vector<double> sv;                     // singular values of J
  double coh_thresh = 0;                      // threshold actually used (from fa_alpha, M)
};

namespace l1detail {

// cyclic Jacobi eigenvalues of symmetric A (n<=12), for rank of J^T J
inline std::vector<double> sym_eig(std::vector<double> A, int n) {
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
    if (off < 1e-24) break;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) {
        double apq = A[p * n + q];
        if (std::fabs(apq) < 1e-30) continue;
        double theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          double akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          double apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
        }
      }
  }
  std::vector<double> ev(n);
  for (int i = 0; i < n; ++i) ev[i] = A[i * n + i];
  return ev;
}

// histogram MI in nats between two equal-length series, minus analytic bias.
// ponytail: 16x16 fixed bins, bias-corrected; kernel/kNN estimators only if this
// ever misses a real coupling on the rig.
inline double mutual_info(const std::vector<double>& x, const std::vector<double>& y) {
  constexpr int B = 16;
  auto edges = [](const std::vector<double>& v, double& lo, double& w) {
    lo = v[0]; double hi = v[0];
    for (double t : v) { lo = t < lo ? t : lo; hi = t > hi ? t : hi; }
    w = (hi - lo) / B + 1e-300;
  };
  double xlo, xw, ylo, yw;
  edges(x, xlo, xw); edges(y, ylo, yw);
  std::vector<double> pxy(B * B, 0), px(B, 0), py(B, 0);
  size_t T = x.size();
  for (size_t t = 0; t < T; ++t) {
    int i = static_cast<int>((x[t] - xlo) / xw); i = i < 0 ? 0 : (i >= B ? B - 1 : i);
    int j = static_cast<int>((y[t] - ylo) / yw); j = j < 0 ? 0 : (j >= B ? B - 1 : j);
    pxy[i * B + j] += 1.0;
  }
  double mi = 0;
  for (int i = 0; i < B; ++i)
    for (int j = 0; j < B; ++j) { px[i] += pxy[i * B + j]; py[j] += pxy[i * B + j]; }
  for (int i = 0; i < B; ++i)
    for (int j = 0; j < B; ++j)
      if (pxy[i * B + j] > 0)
        mi += pxy[i * B + j] / T * std::log(pxy[i * B + j] * T / (px[i] * py[j]));
  double bias = (B - 1.0) * (B - 1.0) / (2.0 * T);  // Miller-Madow
  return mi - bias;
}

}  // namespace l1detail

// step(cmd[n_act]) -> writes sens[n_sens]; the ONLY interface to the plant (real or sim).
using PlantStep = std::function<void(const double*, double*)>;

inline L1Report l1_identify(PlantStep step, int n_act, int n_sens, const L1Config& cfg = {}) {
  const int N = cfg.window, M = cfg.n_windows;
  const size_t T = static_cast<size_t>(N) * M;
  const double TWO_PI = 6.283185307179586;

  // 1) excite with private-frequency multisines; record everything
  std::vector<double> cmds(T * n_act), sens(T * n_sens), s_row(n_sens);
  for (size_t t = 0; t < T; ++t) {
    for (int i = 0; i < n_act; ++i)
      cmds[t * n_act + i] = cfg.amp * std::sin(TWO_PI * cfg.bins[i] * double(t % N) / N);
    step(&cmds[t * n_act], s_row.data());
    for (int c = 0; c < n_sens; ++c) sens[t * n_sens + c] = s_row[c];
  }

  // 2) Welch cross/auto spectra at each actuator's private bin (Eq. 5.8)
  auto dft_bin = [&](const double* x, size_t stride, size_t w0, int k) {
    std::complex<double> X(0, 0);
    for (int t = 0; t < N; ++t) {
      double ph = TWO_PI * k * t / N;
      X += x[(w0 + t) * stride] * std::complex<double>(std::cos(ph), -std::sin(ph));
    }
    return X;
  };

  L1Report R;
  R.coh.assign(n_sens, std::vector<double>(n_act, 0));
  R.delay.assign(n_sens, -1);
  R.kind.assign(n_sens, ChanKind::Unidentified);
  R.coh_thresh = 1.0 - std::pow(cfg.fa_alpha, 1.0 / (M - 1));

  for (int c = 0; c < n_sens; ++c) {
    double best_coh = 0; int best_act = -1; std::complex<double> best_Sxy;
    for (int i = 0; i < n_act; ++i) {
      std::complex<double> Sxy(0, 0);
      double Sxx = 0, Syy = 0;
      for (int w = 0; w < M; ++w) {
        size_t w0 = static_cast<size_t>(w) * N;
        auto X = dft_bin(&sens[c], n_sens, w0, cfg.bins[i]);
        auto A = dft_bin(&cmds[i], n_act, w0, cfg.bins[i]);
        Sxy += X * std::conj(A);
        Sxx += std::norm(X);
        Syy += std::norm(A);
      }
      double g2 = std::norm(Sxy) / (Sxx * Syy + 1e-300);
      R.coh[c][i] = g2;
      if (g2 > best_coh) { best_coh = g2; best_act = i; best_Sxy = Sxy; }
    }
    if (best_coh > R.coh_thresh) {
      R.kind[c] = ChanKind::Linear;
      // delay from cross-spectrum phase: s(t)=J a(t-d) => arg(Sxy) = -2*pi*f*d
      double f = double(cfg.bins[best_act]) / N;
      double d = -std::arg(best_Sxy) / (TWO_PI * f);
      R.delay[c] = static_cast<int>(std::lround(d));
    }
  }

  // 3) MI screening for channels that failed coherence everywhere (nonlinear couplings)
  for (int c = 0; c < n_sens; ++c) {
    if (R.kind[c] != ChanKind::Unidentified) continue;
    std::vector<double> sc(T);
    for (size_t t = 0; t < T; ++t) sc[t] = sens[t * n_sens + c];
    for (int i = 0; i < n_act; ++i) {
      std::vector<double> ai(T);
      for (size_t t = 0; t < T; ++t) ai[t] = cmds[t * n_act + i];
      if (l1detail::mutual_info(ai, sc) > 3.0 * (15.0 * 15.0) / (2.0 * T)) {
        R.kind[c] = ChanKind::Nonlinear;  // local-linearization-only contract
        break;
      }
    }
  }

  // 4) RLS Jacobian per Linear channel, delay-compensated, mean-removed (Eq. 5.6)
  std::vector<double> amean(n_act, 0), smean(n_sens, 0);
  for (size_t t = 0; t < T; ++t) {
    for (int i = 0; i < n_act; ++i) amean[i] += cmds[t * n_act + i];
    for (int c = 0; c < n_sens; ++c) smean[c] += sens[t * n_sens + c];
  }
  for (auto& v : amean) v /= double(T);
  for (auto& v : smean) v /= double(T);

  for (int c = 0; c < n_sens; ++c) {
    if (R.kind[c] != ChanKind::Linear) continue;
    int d = R.delay[c] > 0 ? R.delay[c] : 0;
    std::vector<double> th(n_act, 0), P(n_act * n_act, 0), Pphi(n_act), K(n_act);
    for (int i = 0; i < n_act; ++i) P[i * n_act + i] = 1e6;
    for (size_t t = 0; t + d < T; ++t) {
      double y = sens[(t + d) * n_sens + c] - smean[c];
      const double* a = &cmds[t * n_act];
      double err = y;
      for (int i = 0; i < n_act; ++i) {
        Pphi[i] = 0;
        for (int j = 0; j < n_act; ++j) Pphi[i] += P[i * n_act + j] * (a[j] - amean[j]);
      }
      double denom = 1.0;
      for (int i = 0; i < n_act; ++i) denom += (a[i] - amean[i]) * Pphi[i];
      for (int i = 0; i < n_act; ++i) { K[i] = Pphi[i] / denom; err -= th[i] * (a[i] - amean[i]); }
      for (int i = 0; i < n_act; ++i) th[i] += K[i] * err;
      for (int i = 0; i < n_act; ++i)
        for (int j = 0; j < n_act; ++j) P[i * n_act + j] -= K[i] * Pphi[j];
    }
    R.J.push_back(th);
    R.jac_rows.push_back(c);
  }

  // 5) d_hat = numerical rank of J via eig(J^T J) (Eq. 5.7)
  int nr = static_cast<int>(R.J.size());
  if (nr > 0) {
    std::vector<double> JtJ(n_act * n_act, 0);
    for (int r = 0; r < nr; ++r)
      for (int i = 0; i < n_act; ++i)
        for (int j = 0; j < n_act; ++j) JtJ[i * n_act + j] += R.J[r][i] * R.J[r][j];
    auto ev = l1detail::sym_eig(JtJ, n_act);
    double svmax = 0;
    for (double e : ev) {
      double sv = std::sqrt(e > 0 ? e : 0);
      R.sv.push_back(sv);
      svmax = sv > svmax ? sv : svmax;
    }
    for (double sv : R.sv)
      if (sv > cfg.rank_rtol * svmax) ++R.d_hat;
  }
  return R;
}

}  // namespace usk
