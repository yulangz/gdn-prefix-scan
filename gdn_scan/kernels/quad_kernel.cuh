// Host schedules a single chain as up, top, down. Never reads a previous pass's
// summaries. The first level of a reverse traversal reads M in the opposite layout.
#pragma once
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
namespace quad {
using U = unsigned;
using BF = __nv_bfloat16;
using BF2 = __nv_bfloat162;
constexpr int DD = 16384;
enum Phase { Rise, Root, Scatter };
struct Layer {
  const float *m, *b;
  float *x;
  int n;
};
struct Step {
  Layer a, u;
  int heads, radix, phase;
  bool rev, nil;
};
template <int N> struct Group {
  int head, row, g, base, start, end, pi;
  bool up, prod, empty;
  __device__ Group(Step p) {
    row = (blockIdx.x % (128 / N)) * N;
    int t = blockIdx.x / (128 / N);
    head = t % p.heads;
    int task = t / p.heads;
    up = p.phase == Rise;
    g = up ? task / 2 : task;
    prod = up && !(task & 1);
    empty = !up && p.nil && !g;
    base = g * p.radix;
    start = base + int(up || empty);
    end = up ? base + p.radix : min(base + p.radix, p.a.n) - 1;
    pi = (g * p.heads + head) * DD + row * 128;
  }
  __device__ int offset(Step p, int j) const {
    return ((p.rev ? p.a.n - 1 - j : j) * p.heads + head) * DD;
  }
  __device__ float seed(Step p, int v, int c) const {
    int i = offset(p, base);
    if (up)
      return prod ? p.a.m[i + (p.rev ? c * 128 + row + v : (row + v) * 128 + c)]
                  : p.a.b[i + (row + v) * 128 + c];
    if (empty)
      return p.a.b[i + (row + v) * 128 + c];
    if (p.phase == Root)
      return p.u.x[head * DD + c * 128 + row + v];
    return p.u.x[pi + v * 128 + c];
  }
  __device__ float *out(Step p, int j) const {
    if (!up)
      return p.a.x + offset(p, j) + row * 128;
    return const_cast<float *>(prod ? p.u.m : p.u.b) + pi;
  }
};
constexpr int tasks(int phase, int parent) {
  return phase == Rise ? 2 * (parent - 1) : phase == Root ? 1 : parent;
}
__device__ __forceinline__ U tf(float x) {
  U r;
  asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(r) : "f"(x));
  return r;
}
template <int P> constexpr int planes = P == 9 ? 3 : P == 3 ? 2 : 1;
template <int P> constexpr int terms = P == 9 ? 9 : P == 3 ? 3 : 1;
// Increasing magnitude order by residual degree. A is M^T, B is X^T.
// (22,21,12,20,11,02,10,01,00) or (10,01,00). All K panels of a term
// accumulate into FP32 before proceeding to the next term. H is added once.
template <int P> __host__ __device__ constexpr int ia(int t) {
  return P == 9 ? (t == 0 || t == 1 || t == 3 ? 2 : t == 2 || t == 4 || t == 6 ? 1 : 0) : P == 3 && t == 0;
}
template <int P> __host__ __device__ constexpr int ib(int t) {
  return P == 9 ? (t == 0 || t == 2 || t == 5 ? 2 : t == 1 || t == 4 || t == 7 ? 1 : 0) : P == 3 && t == 1;
}
template <int P> struct Parts {
  U v[planes<P>];
  __device__ __forceinline__ void set(float x, float y = 0) {
    if constexpr (P == 1)
      v[0] = tf(x);
    else {
#pragma unroll
      for (int i = 0; i < planes<P>; i++) {
        BF2 pair = __floats2bfloat162_rn(x, y);
        v[i] = *reinterpret_cast<U *>(&pair);
        float2 high = __bfloat1622float2(pair);
        x = __fsub_rn(x, high.x);
        y = __fsub_rn(y, high.y);
      }
    }
  }
};
} // namespace quad
#define QUAD_ENTRY                                                                                           \
  extern "C" int stage(const float *m, const float *b, float *x, const float *pm, const float *pb,           \
                       float *px, int n, int np, int h, int rev, int nil, int role, int radix, int kind,     \
                       int init, cudaStream_t st)
#define QUAD_STEP quad::Step p = {{m, b, x, n}, {pm, pb, px, np}, h, radix, role, bool(rev), bool(nil)}
