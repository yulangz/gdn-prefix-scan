// Identical FP32 base to the PAIR wide path with a one-row CTA added.
#define PAIR_WIDE
#include "pair_scan.cuh"
#include "quad_kernel.cuh"
QUAD_ENTRY {
  if (role == 3) {
    if (n <= 1 + nil)
      return 0;
    paired::pair_adjoint<<<16 * (n - 1 - nil) * h, 256, 0, st>>>(m + 16384 * h, x + 16384 * h);
    return cudaGetLastError();
  }
  paired::Level a{m, b, x, n}, u{pm, pb, px, np};
  auto phase = paired::Phase(role);
  if (kind == 1)
    return paired::start<1>(a, u, h, radix, rev, nil, true, phase, st, init);
  return paired::launch(kind, a, u, h, radix, rev, nil, true, phase, st, init);
}
