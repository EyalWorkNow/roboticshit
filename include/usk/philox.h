#pragma once
// Philox4x32-10 counter-based RNG (Salmon et al., Random123).
// Deterministic: stream is a pure function of (key, counter). See USK_SPEC.md §7.6.
#include <cstdint>

#if defined(__CUDACC__)
#define USK_HD __host__ __device__
#else
#define USK_HD
#endif

namespace usk {

struct Philox4 {
  uint32_t v[4];
};

namespace detail {
USK_HD inline void mulhilo(uint32_t a, uint32_t b, uint32_t& hi, uint32_t& lo) {
  uint64_t p = static_cast<uint64_t>(a) * b;
  hi = static_cast<uint32_t>(p >> 32);
  lo = static_cast<uint32_t>(p);
}
}  // namespace detail

USK_HD inline Philox4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                    uint32_t k0, uint32_t k1) {
  constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
  for (int r = 0; r < 10; ++r) {
    uint32_t hi0, lo0, hi1, lo1;
    detail::mulhilo(M0, c0, hi0, lo0);
    detail::mulhilo(M1, c2, hi1, lo1);
    uint32_t n0 = hi1 ^ c1 ^ k0, n1 = lo1, n2 = hi0 ^ c3 ^ k1, n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    k0 += W0; k1 += W1;
  }
  return {{c0, c1, c2, c3}};
}

// Convenience stream: seed = key, idx = 64-bit counter. u01 in (0,1).
struct Rng {
  uint32_t k0, k1;
  uint64_t idx = 0;
  Philox4 buf{};
  int have = 0;

  USK_HD explicit Rng(uint64_t seed)
      : k0(static_cast<uint32_t>(seed)), k1(static_cast<uint32_t>(seed >> 32)) {}

  USK_HD uint32_t next_u32() {
    if (have == 0) {
      buf = philox4x32_10(static_cast<uint32_t>(idx), static_cast<uint32_t>(idx >> 32), 0, 0,
                          k0, k1);
      ++idx;
      have = 4;
    }
    return buf.v[--have];
  }
  USK_HD double u01() { return (next_u32() + 0.5) * (1.0 / 4294967296.0); }
  USK_HD double uniform(double lo, double hi) { return lo + (hi - lo) * u01(); }
};

}  // namespace usk
