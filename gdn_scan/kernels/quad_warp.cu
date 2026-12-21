// Warp Tensor Core version. Packed root schedules have a separate packing pass.
#include "quad_kernel.cuh"
namespace quad {
template <int P> __device__ __forceinline__ void mul(U a0, U a1, U a2, U a3, U b0, U b1, float4 &c) {
#define DO_MMA(inst)                                                                                         \
  asm volatile(inst " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"                                    \
               : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)                                                  \
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))
  if constexpr (P == 1)
    DO_MMA("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32");
  else
    DO_MMA("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32");
#undef DO_MMA
}
template <int P> __device__ __forceinline__ int at(int r, int c) {
  return r * 128 + (c ^ ((r & 3) * 8) ^ ((r & 4)));
}
#ifdef QUAD_V2
// Convert a root's M just once for all its independent V panels. Includes
// the reverse transpose when the root is the original chain.
template <int P> __global__ void quad_pack(Step p) {
  __shared__ float tile[32][33];
  int x = threadIdx.x % 32, y = threadIdx.x / 32;
  int i = blockIdx.x / 16 + (p.rev ? 1 : int(p.nil)) * p.heads;
  int k = 32 * ((blockIdx.x / 4) % 4), n = 32 * (blockIdx.x % 4);
  const float *m = p.a.m + i * DD;
  U *q = (U *)p.u.m + i * (P == 9 ? 24576 : 16384);
#pragma unroll
  for (int r = y; r < 32; r += 8)
    tile[r][x] = p.rev ? m[(n + r) * 128 + k + x] : m[(k + r) * 128 + n + x];
  __syncthreads();
  constexpr int step = P == 1 ? 1 : 2;
#pragma unroll
  for (int r = y * step; r < 32; r += 8 * step) {
    Parts<P> a;
    if constexpr (P == 1)
      a.set(p.rev ? tile[x][r] : tile[r][x]);
    else
      a.set(p.rev ? tile[x][r] : tile[r][x], p.rev ? tile[x][r + 1] : tile[r + 1][x]);
#pragma unroll
    for (int c = 0; c < planes<P>; c++)
      q[c * 8192 + (k + r) / step * 128 + n + x] = a.v[c];
  }
}
#endif
template <int P, int N, bool Pack = false, int Reverse = -1>
__global__ __launch_bounds__(256, 1) void quad_warp(Step p) {
  Group<N> g(p);
  if (g.prod && !g.g && p.nil)
    return;
  constexpr int Words = Pack && P == 9 ? 24576 : DD;
  constexpr int NR = N <= 8 ? 8 : N, S = NR + (P == 1 ? 8 : 4), Page = Words + 128 * N;
  constexpr int Times = NR / 8, K = P == 1 ? 8 : 16, Stages = 128 / K;
  extern __shared__ float data[];
  float *z = data + 2 * Page;
  int t = threadIdx.x, l = t % 32, r = t / 32 * 16 + l / 4, u = (l % 4) * 2;
  auto page = [&](int j) {
    if (j < g.end) {
      float *a = data + ((j - g.start) & 1) * Page;
      int pos = g.offset(p, j);
#pragma unroll
      for (int i = 0; i < Words / 1024; i++) {
        int w = (t + i * 256) * 4;
        __pipeline_memcpy_async(a + at<P>(w / 128, w % 128), p.a.m + (pos / DD) * Words + w, 16);
      }
      if (!g.prod) {
#pragma unroll
        for (int i = t * 4; i < N * 128; i += 1024)
          __pipeline_memcpy_async(a + Words + i, p.a.b + pos + g.row * 128 + i, 16);
      }
    }
    __pipeline_commit();
  };
  page(g.start);
#pragma unroll
  for (int i = t; i < 128 * NR; i += 256) {
    int v = i / 128, c = i % 128;
    float a = v < N ? g.seed(p, v, c) : 0.f;
    z[c * S + v] = a;
    if (g.empty && v < N)
      g.out(p, 0)[i] = 0.f;
  }
  __syncthreads();
  for (int j = g.start; j < g.end; j++) {
    page(j + 1);
    float *mat = data + ((j - g.start) & 1) * Page;
    __pipeline_wait_prior(1);
    __syncthreads();
    if (!g.up) {
#pragma unroll
      for (int i = t; i < 128 * N; i += 256)
        g.out(p, j)[i] = z[(i % 128) * S + i / 128];
    }
    Parts<P> A[Stages][4], B[Stages][Times][2];
    float4 d[Times] = {};
#pragma unroll
    for (int k = 0; k < Stages; k++) {
      int base = k * K + (l & 3) * (K / 8);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int n = r + (i & 1) * 8, kk = base + (i / 2) * (K / 2);
        auto a = [&](int q) {
          return mat[(Reverse == -1 ? p.rev : bool(Reverse)) ? at<P>(n, q) : at<P>(q, n)];
        };
        if constexpr (Pack) {
#pragma unroll
          for (int c = 0; c < planes<P>; c++)
            A[k][i].v[c] = ((U *)mat)[at<P>(kk / (K / 8), n) + c * 8192];
        } else if constexpr (P == 1)
          A[k][i].set(a(kk));
        else
          A[k][i].set(a(kk), a(kk + 1));
      }
#pragma unroll
      for (int panel = 0; panel < Times; panel++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
          int kk = base + i * (K / 2);
          int ix = kk * S + l / 4 + panel * 8;
          if constexpr (P == 1)
            B[k][panel][i].set(z[ix]);
          else
            B[k][panel][i].set(z[ix], z[ix + S]);
        }
      }
    }
#pragma unroll
    for (int t0 = 0; t0 < terms<P>; t0++) {
#pragma unroll
      for (int k = 0; k < Stages; k++) {
        int a = ia<P>(t0), b = ib<P>(t0);
#pragma unroll
        for (int m = 0; m < Times; m++) {
          mul<P>(A[k][0].v[a], A[k][1].v[a], A[k][2].v[a], A[k][3].v[a], B[k][m][0].v[b], B[k][m][1].v[b],
                 d[m]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int panel = 0; panel < Times; panel++) {
      int v = panel * 8 + u;
      float4 x = d[panel];
      if (!g.prod && v < N) {
        const float *q = mat + Words + 128 * v + r;
        x.x += q[0];
        x.y += q[128];
        x.z += q[8];
        x.w += q[136];
      }
      *reinterpret_cast<float2 *>(z + r * S + v) = make_float2(x.x, x.y);
      *reinterpret_cast<float2 *>(z + (r + 8) * S + v) = make_float2(x.z, x.w);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = t; i < 128 * N; i += 256)
    g.out(p, g.end)[i] = z[(i % 128) * S + i / 128];
}
template <int P, int N, bool Pack = false> int launch(Step p, int init, cudaStream_t st) {
  constexpr int B =
      (2 * ((Pack && P == 9 ? 24576 : DD) + 128 * N) + ((N < 8 ? 8 : N) + (P == 1 ? 8 : 4)) * 128) * 4;
#ifdef QUAD_V2
  if constexpr (!Pack) {
    if (init) {
      int e = cudaFuncSetAttribute(quad_warp<P, N, false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, B);
      if (e)
        return e;
      return cudaFuncSetAttribute(quad_warp<P, N, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, B);
    }
    int grid = tasks(p.phase, p.u.n) * p.heads * (128 / N);
    if (p.rev)
      quad_warp<P, N, false, 1><<<grid, 256, B, st>>>(p);
    else
      quad_warp<P, N, false, 0><<<grid, 256, B, st>>>(p);
    return cudaGetLastError();
  }
#endif
  if (init)
    return cudaFuncSetAttribute(quad_warp<P, N, Pack>, cudaFuncAttributeMaxDynamicSharedMemorySize, B);
  int grid = tasks(p.phase, p.u.n) * p.heads * (128 / N);
  quad_warp<P, N, Pack><<<grid, 256, B, st>>>(p);
  return cudaGetLastError();
}
} // namespace quad
QUAD_ENTRY {
  QUAD_STEP;
#ifdef QUAD_V2
  if (role == 4) {
    if (n - 1 > nil)
      quad::quad_pack<PREC><<<16 * h *(n - 1 - nil), 256, 0, st>>>(p);
    return cudaGetLastError();
  }
  if (kind == 402)
    return quad::launch<PREC, 2, true>(p, init, st);
  if (kind == 404)
    return quad::launch<PREC, 4, true>(p, init, st);
  if (kind == 408)
    return quad::launch<PREC, 8, true>(p, init, st);
#endif
#define CALL(w)                                                                                              \
  if (kind == 100 + w)                                                                                       \
  return quad::launch<PREC, w>(p, init, st)
  CALL(4);
  CALL(8);
  CALL(16);
#undef CALL
  return 977;
}
