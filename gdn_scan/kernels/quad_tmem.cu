// Double-buffered M, dedicated producers. Reuses the original Blackwell
// tcgen05 atom, TMEM readout and the mbarrier protocol from the TMEM study.
#include <cuda_runtime.h>
#include "quad_kernel.cuh"
#include "tmem_tile.cuh"
namespace quad {
using tm_tile::drain;
using tm_tile::sm;
using tm_tile::wait;
using U64 = unsigned long long;

template <int H> __device__ __forceinline__ int loc32(int row, int col) {
  return (col / 32) * H * 32 + row * 32 + ((col & 31) ^ ((row & 7) * 4));
}
template <int H, bool MN> __device__ __forceinline__ U64 desc32(const U *plane, int k) {
  constexpr U64 lbo = MN ? H * 8 : 1;
  constexpr U64 bits = (2ull << 61) | (1ull << 46) | (64ull << 32) | (lbo << 16);
  return bits | ((sm(plane) >> 4) + (MN ? k * 8 : (k / 32) * (H * 8) + (k % 32) / 4));
}
template <int P, int N, bool MN> __device__ __forceinline__ void product(U addr, const U *a, const U *b) {
  if constexpr (P == 1) {
    constexpr U spec =
        (8u << 24) | ((N / 8) << 17) | (MN ? 1u << 15 : 0) | (2u << 10) | (2u << 7) | (1u << 4);
#pragma unroll
    for (int k = 0; k < 128; k += 8) {
      U64 da = desc32<128, MN>(a, k), db = desc32<N, false>(b, k);
      asm volatile("{.reg .pred acc; setp.ne.b32 acc,%4,0;\n"
                   "tcgen05.mma.cta_group::1.kind::tf32 [%0],%1,%2,%3,{%5,%5,%5,%5},acc;}\n" ::"r"(addr),
                   "l"(da), "l"(db), "r"(spec), "r"(k), "r"(0)
                   : "memory");
    }
  } else {
#pragma unroll
    for (int t = 0; t < terms<P>; t++) {
#pragma unroll
      for (int k = 0; k < 128; k += 16) {
        U64 da = tm_tile::desc<128, MN>(reinterpret_cast<const BF *>(a) + ia<P>(t) * DD, k);
        U64 db = tm_tile::desc<N, false>(reinterpret_cast<const BF *>(b) + ib<P>(t) * N * 128, k);
        tm_tile::umma<N, MN>(addr, da, db, t != 0 || k != 0);
      }
    }
  }
}
template <int P, int Producers>
__device__ __forceinline__ void stageM(U *a, const float *m, int t, bool rev) {
  if constexpr (P == 1) {
    if (!rev) {
      // TF32 A in K-major for both directions. A warp transposes 4 rows
      // by 8 columns, retaining full 32-byte sectors and distinct banks.
#pragma unroll 8
      for (int i = t; i < DD; i += Producers) {
        int row = (i / 512) * 4 + (i / 8) % 4, col = (i / 32) % 16 * 8 + i % 8;
        a[loc32<128>(col, row)] = tf(m[row * 128 + col]);
      }
      return;
    }
  }
#ifdef QUAD_V2
#pragma unroll 8
#else
#pragma unroll 4
#endif
  for (int i = 0; i < 4096 / Producers; i++) {
    int ix = (t + Producers * i) * 4;
    float4 v = *reinterpret_cast<const float4 *>(m + ix);
    if constexpr (P == 1) {
      int j = loc32<128>(ix / 128, ix % 128);
      *reinterpret_cast<uint4 *>(a + j) = make_uint4(tf(v.x), tf(v.y), tf(v.z), tf(v.w));
    } else {
      int j = tm_tile::loc<128>(ix / 128, ix % 128) / 2;
      Parts<P> x, y;
      x.set(v.x, v.y);
      y.set(v.z, v.w);
#pragma unroll
      for (int c = 0; c < planes<P>; c++)
        *reinterpret_cast<uint2 *>(a + j + c * 8192) = make_uint2(x.v[c], y.v[c]);
    }
  }
}
template <int P> constexpr int words = P == 9 ? 24576 : 16384;
template <int P, int N, int Producers>
__global__ __launch_bounds__(128 + Producers, 1) void quad_tmem(Step p) {
  Group<N> g(p);
  if (g.prod && !g.g && p.nil)
    return;
  extern __shared__ __align__(1024) unsigned char data[];
  constexpr int Cols = N < 32 ? 32 : N;
  int tid = threadIdx.x;
  U *a = reinterpret_cast<U *>(data);
  U *b = a + 2 * words<P>;
  U *control = b + words<P> * N / 128;
  U bar = sm(control);
  if (!tid)
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar) : "memory");
  if (tid < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1;" ::"r"(sm(control + 2)),
                 "r"(Cols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  float v[N];
  if (tid >= 128) {
    if (g.start < g.end)
      stageM<P, Producers>(a, p.a.m + g.offset(p, g.start), tid - 128, p.rev);
  } else {
#ifdef QUAD_V2
    // Resolve the role and orientation once. Leaving this conditional in
    // a 64-way unroll produces hundreds of extra global load/store opcodes.
    const float *seed = g.up              ? (g.prod ? p.a.m : p.a.b) + g.offset(p, g.base)
                        : g.empty         ? p.a.b + g.offset(p, g.base)
                        : p.phase == Root ? p.u.x + g.head * DD
                                          : p.u.x + g.pi - g.row * 128;
    bool tr = (p.phase == Root && !g.empty) || (g.prod && p.rev);
#pragma unroll
    for (int r = 0; r < N; r++)
      v[r] = seed[tr ? tid * 128 + g.row + r : (g.row + r) * 128 + tid];
    if (g.empty) {
      float *zero = g.out(p, 0);
#pragma unroll
      for (int r = 0; r < N; r++)
        zero[128 * r + tid] = 0.f;
    }
    if (!g.up) {
      float *first = g.out(p, g.start);
#pragma unroll
      for (int r = 0; r < N; r++)
        first[128 * r + tid] = v[r];
    }
#else
#pragma unroll
    for (int r = 0; r < N; r++) {
      v[r] = g.seed(p, r, tid);
      if (g.empty)
        g.out(p, 0)[128 * r + tid] = 0.f;
      if (!g.up)
        g.out(p, g.start)[128 * r + tid] = v[r];
    }
#endif
  }
#pragma unroll 1
  for (int j = g.start; j < g.end; j++) {
    int idx = (j - g.start) & 1;
    if (tid < 128) {
#pragma unroll
      for (int r = 0; r < N; r++) {
        float x = v[r];
        if constexpr (P == 1)
          b[loc32<N>(r, tid)] = tf(x);
        else {
          BF *y = reinterpret_cast<BF *>(b) + tm_tile::loc<N>(r, tid);
#pragma unroll
          for (int a0 = 0; a0 < planes<P>; a0++) {
            BF h = __float2bfloat16_rn(x);
            y[a0 * 128 * N] = h;
            x = __fsub_rn(x, __bfloat162float(h));
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid >= 128) {
      if (j + 1 < g.end)
        stageM<P, Producers>(a + (idx ^ 1) * words<P>, p.a.m + g.offset(p, j + 1), tid - 128, p.rev);
    } else {
      U tm = control[2];
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if (tid == 0) {
        U *src = a + idx * words<P>;
        if (p.rev || P == 1)
          product<P, N, false>(tm, src, b);
        else
          product<P, N, true>(tm, src, b);
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar)
                     : "memory");
      }
      float add[N];
      if (!g.prod) {
        const float *bias = p.a.b + g.offset(p, j) + g.row * 128;
#pragma unroll
        for (int r = 0; r < N; r++)
          add[r] = bias[r * 128 + tid];
      }
      wait(bar, idx);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
      for (int r = 0; r < N; r += 16)
        drain(tm + ((tid / 32) << 21) + r, v + r);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if (!g.prod) {
#pragma unroll
        for (int r = 0; r < N; r++)
          v[r] += add[r];
      }
      if (!g.up || j + 1 == g.end) {
#ifdef QUAD_V2
        float *dst = g.out(p, j + 1);
#pragma unroll
        for (int r = 0; r < N; r++)
          dst[128 * r + tid] = v[r];
#else
#pragma unroll
        for (int r = 0; r < N; r++)
          g.out(p, j + 1)[r * 128 + tid] = v[r];
#endif
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
  }
  __syncthreads();
  if (!tid)
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
  if (tid < 32)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;" ::"r"(control[2]), "r"(Cols)
                 : "memory");
}
template <int P, int N, int Producers> int launch(Step p, int init, cudaStream_t st) {
  constexpr int B = (2 * words<P> + words<P> * N / 128) * 4 + 16;
  if (init)
    return cudaFuncSetAttribute(quad_tmem<P, N, Producers>, cudaFuncAttributeMaxDynamicSharedMemorySize, B);
  int grid = tasks(p.phase, p.u.n) * p.heads * (128 / N);
  quad_tmem<P, N, Producers><<<grid, 128 + Producers, B, st>>>(p);
  return cudaGetLastError();
}
} // namespace quad
QUAD_ENTRY {
  QUAD_STEP;
#define C(w)                                                                                                 \
  if (kind == 200 + w)                                                                                       \
    return quad::launch<PREC, w, 256>(p, init, st);                                                          \
  if (kind == 300 + w)                                                                                       \
  return quad::launch<PREC, w, 128>(p, init, st)
  C(16);
  C(32);
#if PREC != 9
  C(64);
#endif
  return 982;
}
