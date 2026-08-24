// Determinism harness gate: Philox known-answer + bit-exact stream replay.
#include <cassert>
#include <cstdio>

#include "usk/philox.h"

int main() {
  // Known-answer test from the Random123 distribution (philox4x32-10, ctr=0, key=0).
  usk::Philox4 r = usk::philox4x32_10(0, 0, 0, 0, 0, 0);
  assert(r.v[0] == 0x6627e8d5u && r.v[1] == 0xe169c58du && r.v[2] == 0xbc57ac4cu &&
         r.v[3] == 0x9b00dbd8u);

  // Bit-exact replay: same seed => identical stream; different seed => different.
  usk::Rng a(42), b(42), c(43);
  bool differ = false;
  for (int i = 0; i < 4096; ++i) {
    uint32_t x = a.next_u32();
    assert(x == b.next_u32());
    if (x != c.next_u32()) differ = true;
  }
  assert(differ);

  // u01 in (0,1), deterministic.
  usk::Rng d(7);
  for (int i = 0; i < 1000; ++i) {
    double u = d.u01();
    assert(u > 0.0 && u < 1.0);
  }

  std::puts("test_philox: OK");
  return 0;
}
