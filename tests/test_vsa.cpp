// Wk-5 gate (USK_SPEC.md §11): FPE kernel property test + capacity contract.
// Includes the §5.12 falsifier: poses inside one tolerance band must stay above the
// decode threshold; far poses must fall below it.
#include <cassert>
#include <cmath>
#include <cstdio>

#include "usk/l3_vsa.h"

using namespace usk;

int main() {
  Vsa vsa(8192, /*seed=*/99);
  const double NOISE_FLOOR = 5.0 / std::sqrt(2.0 * 8192);  // 5 sigma of mean-cos of random pair

  // 1) quasi-orthogonality (prior P11)
  HV a = vsa.random_hv(), b = vsa.random_hv();
  assert(std::fabs(Vsa::sim(a, b)) < NOISE_FLOOR);
  assert(Vsa::sim(a, a) > 0.9999);

  // 2) bind/unbind exact inverse
  HV ab = Vsa::bind(a, b);
  assert(Vsa::sim(Vsa::unbind(ab, b), a) > 0.9999);
  assert(std::fabs(Vsa::sim(ab, a)) < NOISE_FLOOR);  // bound vector dissimilar to factors

  // 3) bundle capacity at the ledger cap: k=64 members out of N=1024, all decodable
  const int N = 1024, K = 64;
  std::vector<HV> items(N);
  for (int i = 0; i < N; ++i) { items[i] = vsa.random_hv(); vsa.intern(items[i]); }
  std::vector<const HV*> members;
  for (int i = 0; i < K; ++i) members.push_back(&items[i * 3]);  // spread over memory
  HV bun = Vsa::bundle(members);
  // phasor-bundle member similarity: E[sim] ~ sqrt(pi/(4k)) (~0.11 at k=64);
  // gate at half the expectation, which still sits ~6x above the random-pair floor
  const double MEMBER_FLOOR = 0.5 * std::sqrt(3.14159265358979323846 / (4.0 * K));
  double worst_margin = 1;
  for (int i = 0; i < K; ++i) {
    double s_in = Vsa::sim(bun, *members[i]);
    worst_margin = std::fmin(worst_margin, s_in);
    assert(s_in > MEMBER_FLOOR);  // every member detectable
  }
  double worst_out = 0;
  for (int i = 1; i < N; i += 3)  // non-members
    worst_out = std::fmax(worst_out, std::fabs(Vsa::sim(bun, items[i])));
  std::printf("bundle k=%d: worst member sim %.4f, worst non-member %.4f\n",
              K, worst_margin, worst_out);
  assert(worst_margin > worst_out);  // separation

  // 4) FPE kernel property (§5.12 falsifier)
  double tol[6] = {0.01, 0.01, 0.01, 0.005, 0.005, 0.005};  // tolerance bands (§8)
  double sigma[6];                                          // calibration rule: 2x tol
  for (int j = 0; j < 6; ++j) sigma[j] = 2.0 * tol[j];
  auto B = vsa.make_fpe_basis(sigma);
  double c0[6] = {0.1, -0.2, 0.05, 0.3, -0.1, 0.02};
  HV v0 = Vsa::fpe_encode(c0, B);
  const double DECODE = 0.1;

  // inside the band: 0.5*tol on every coord, and the worst case full tol on one coord
  double c1[6], c1w[6];
  for (int j = 0; j < 6; ++j) { c1[j] = c0[j] + 0.5 * tol[j]; c1w[j] = c0[j]; }
  c1w[0] += tol[0];  // band edge, single coordinate
  double s_near = Vsa::sim(v0, Vsa::fpe_encode(c1, B));
  double s_edge = Vsa::sim(v0, Vsa::fpe_encode(c1w, B));
  // far outside (10 tol per coord) => below threshold
  double c2[6];
  for (int j = 0; j < 6; ++j) c2[j] = c0[j] + 10.0 * tol[j];
  double s_far = Vsa::sim(v0, Vsa::fpe_encode(c2, B));
  std::printf("FPE: sim(0.5 tol all)=%.3f, sim(band edge)=%.3f, sim(10 tol)=%.3f\n",
              s_near, s_edge, s_far);
  assert(s_near > DECODE);
  assert(s_edge > DECODE);
  assert(std::fabs(s_far) < DECODE);

  // monotone-ish decay over the first band (sampled)
  double prev = 1.0;
  for (double f : {0.25, 0.5, 0.75, 1.0}) {
    double c[6];
    for (int j = 0; j < 6; ++j) c[j] = c0[j] + f * tol[j];
    double s = Vsa::sim(v0, Vsa::fpe_encode(c, B));
    assert(s < prev + 0.02);
    prev = s;
  }

  // 5) ambiguity contract: query with a near-tie must return ambiguous, not silent nearest
  Vsa v2(8192, 7);
  HV x = v2.random_hv();
  v2.intern(x);
  v2.intern(x);  // duplicate => forced tie
  auto qr = v2.query(x);
  assert(qr.ambiguous);

  std::puts("test_vsa: OK");
  return 0;
}
