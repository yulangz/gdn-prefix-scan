#pragma once
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
namespace paired {
constexpr int DD = 128 * 128;
__global__ void pair_adjoint(const float *in, float *out) {
  __shared__ float z[32][33];
  int mat = blockIdx.x / 16, r = (blockIdx.x / 4) % 4 * 32, c = blockIdx.x % 4 * 32;
  int x = threadIdx.x % 32, y = threadIdx.x / 32;
#pragma unroll
  for (int i = 0; i < 32; i += 8)
    z[y + i][x] = in[mat * DD + (r + y + i) * 128 + c + x];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8)
    out[mat * DD + (c + y + i) * 128 + r + x] = z[x][y + i];
}

// Row-vector representation, FP32 only. No persistent checkpoint allocations.
// A chain and a folded tree use the same 4xK32 products and ordered bias-first add.
struct Level {
  const float *m, *b;
  float *x;
  int n;
};
enum Phase { Rise, Root, Scatter };
__device__ __forceinline__ int off(int r, int c) { return r * 128 + (c ^ ((r & 7) * 4)); }
__device__ __forceinline__ float4 read4(const float *p) { return *reinterpret_cast<const float4 *>(p); }
__device__ __forceinline__ void put4(float *p, float4 v) { *reinterpret_cast<float4 *>(p) = v; }
template <int R> constexpr int threads = (R <= 4 ? 128 : R == 32 ? 512 : 256);
template <int R, Phase P>
__global__ __launch_bounds__(threads<R>, 1) void pair_affine(Level child, Level parent, int heads, int radix,
                                                             bool rev, bool zero, bool flip) {
  constexpr int D = R * 128, Page = DD + D, N = threads<R>, G = N / 128, L = R / G;
  extern __shared__ float all[];
  float *z = all + Page * 2, *part = R == 32 ? z : z + D;
  int t = threadIdx.x, l = t % 32, w = t / 32 / G, wr = t / 32 % G;
  int row = (blockIdx.x % (128 / R)) * D, head = (blockIdx.x / (128 / R)) % heads;
  int task = blockIdx.x / ((128 / R) * heads);
  int group = P == Rise ? task / 2 : task;
  bool pure = P == Rise && (task % 2 == 0);
  if (pure && !group && zero)
    return; // leftmost M never needed at a zero seed
  int base = group * radix;
  int end = P == Rise ? base + radix : min(base + radix, child.n) - 1;
  int pi = (group * heads + head) * DD + row;
  auto at = [&](int j) { return ((rev ? child.n - 1 - j : j) * heads + head) * DD; };
  bool nil = P != Rise && zero && group == 0;
  int begin = base + int(P == Rise || nil);
  auto load = [&](float *p, int j) {
    if (j < end) {
      int slot = at(j);
#pragma unroll
      for (int i = 0; i < DD / 4 / N; ++i) {
        int u = (i * N + t) * 4;
        __pipeline_memcpy_async(p + off(u / 128, u % 128), child.m + slot + u, 16);
      }
      if (!pure) {
#pragma unroll
        for (int u = t * 4; u < D; u += N * 4)
          __pipeline_memcpy_async(p + DD + u, child.b + slot + row + u, 16);
      }
    }
    __pipeline_commit();
  };
  load(all, begin);
  // Seed is X_0 (or dHT) at tree root, group prefix on the way down.
  // Publish a prefix only after the corresponding bias tile has been read.
#pragma unroll
  for (int u = t * 4; u < D; u += N * 4) {
    float4 v;
    if constexpr (P == Rise)
      v = read4((pure ? child.m : child.b) + at(base) + row + u);
    else if (nil) {
      auto b = at(base) + row + u;
      v = read4(child.b + b);
      put4(child.x + b, make_float4(0.f, 0.f, 0.f, 0.f));
    } else if (P == Root && flip) {
      auto a = parent.x + head * DD + (row + u) / 128 + (u % 128) * 128;
      v = make_float4(a[0], a[128], a[256], a[384]);
    } else
      v = read4(parent.x + pi + u);
    put4(z + u, v);
  }
  for (int j = begin; j < end; ++j) {
    float *p = all + ((j - begin) & 1) * Page;
    load(all + ((j - begin + 1) & 1) * Page, j + 1);
    __pipeline_wait_prior(1);
    __syncthreads();
    if constexpr (P != Rise) {
#pragma unroll
      for (int u = t * 4; u < D; u += N * 4)
        put4(child.x + at(j) + row + u, read4(z + u));
    }
    float4 acc[L] = {};
#pragma unroll
    for (int k = 0; k < 32; k += 4) {
      float4 y[L], b[4];
#pragma unroll
      for (int i = 0; i < L; ++i)
        y[i] = read4(z + (wr * L + i) * 128 + w * 32 + k);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        b[i] = read4(p + off(w * 32 + k + i, l * 4));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int r = 0; r < L; ++r) {
          float v = i == 0 ? y[r].x : i == 1 ? y[r].y : i == 2 ? y[r].z : y[r].w;
          float2 s = make_float2(v, v);
          float2 lo = __ffma2_rn(s, make_float2(b[i].x, b[i].y), make_float2(acc[r].x, acc[r].y));
          float2 hi = __ffma2_rn(s, make_float2(b[i].z, b[i].w), make_float2(acc[r].z, acc[r].w));
          acc[r] = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
      }
    }
    // In the optional 32-row CTA, the first partial overwrites the previous
    // state. All warps must consume it before this write. Saves 16 KiB.
    if constexpr (R == 32) __syncthreads();
#pragma unroll
    for (int i = 0; i < L; ++i)
      put4(part + w * D + (wr * L + i) * 128 + l * 4, acc[i]);
    __syncthreads();
#pragma unroll
    for (int u = t * 2; u < D; u += N * 2) {
      float2 a = pure ? make_float2(0.f, 0.f) : *reinterpret_cast<float2 *>(p + DD + u);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        a = __fadd2_rn(a, *reinterpret_cast<float2 *>(part + j * D + u));
      *reinterpret_cast<float2 *>(z + u) = a;
    }
    __syncthreads();
  }
#pragma unroll
  for (int u = t * 4; u < D; u += N * 4) {
    float *to = P == Rise ? const_cast<float *>(pure ? parent.m : parent.b) + pi : child.x + at(end) + row;
    put4(to + u, read4(z + u));
  }
}
template <int R>
int start(Level d, Level p, int h, int radix, bool rev, bool zero, bool flip, Phase phase, cudaStream_t s,
          bool init) {
  constexpr int B = sizeof(float) * (2 * DD + (R == 32 ? 6 : 7) * 128 * R);
#define EMIT(kind, count)                                                                                    \
  if (init) {                                                                                                \
    int err = cudaFuncSetAttribute(pair_affine<R, kind>, cudaFuncAttributeMaxDynamicSharedMemorySize, B);    \
    if (err)                                                                                                 \
      return err;                                                                                            \
  } else if (phase == kind) {                                                                                \
    pair_affine<R, kind><<<(count) * h * (128 / R), threads<R>, B, s>>>(d, p, h, radix, rev, zero, flip);    \
    return cudaGetLastError();                                                                               \
  }
  EMIT(Rise, 2 * (p.n - 1))
  EMIT(Root, 1)
  EMIT(Scatter, p.n)
  return init ? 0 : 819;
#undef EMIT
}
int launch(int r, Level d, Level p, int h, int radix, bool rev, bool zero, bool flip, Phase phase,
           cudaStream_t s, bool init) {
#define CALL(k)                                                                                              \
  if (r == k)                                                                                                \
  return start<k>(d, p, h, radix, rev, zero, flip, phase, s, init)
  CALL(2);
  CALL(4);
  CALL(8);
  CALL(16);
#ifdef PAIR_WIDE
  CALL(32);
#endif
#undef CALL
  return 820;
}
} // namespace paired
