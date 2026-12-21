#pragma once
#include <cuda_bf16.h>
// SM103. Compute C^T = M^T X^T directly from X[V,K] and M[K,K].
// One CTA produces N physical V rows. Warp w owns TMEM rows 32*w..32*w+31.
// Residual and leading components occupy separate BF16 planes.
namespace tm_tile {

using u64=unsigned long long;
using u32=unsigned;
using b16=__nv_bfloat16;
__device__ __forceinline__ u32 sm(const void* p){return __cvta_generic_to_shared(p);}
template<int H>
__device__ __forceinline__ int loc(int row,int col){
    return (col>>6)*H*64+row*64+((col&63)^((row&7)*8));
}
// Each plane is 1024-byte aligned. K-major: 8x64 atoms along K.
// MN-major: K reduced over rows, 64 output columns per band.
template<int H,bool MN>
__device__ __forceinline__ u64 desc(const b16* plane,int k){
    constexpr u64 lbo=MN?(H*8):1;
    constexpr u64 bits=(2ull<<61)|(1ull<<46)|(64ull<<32)|(lbo<<16);
    int index=MN?k*8:(k/64)*(H*8)+(k%64)/8;
    return bits|((sm(plane)>>4)+index);
}
template<int N,bool MN>
__device__ __forceinline__ void umma(u32 addr,u64 a,u64 b,int add){
    constexpr u32 spec=(8u<<24)|((N/8)<<17)|(MN?1u<<15:0)|(1u<<10)|(1u<<7)|(1u<<4);
    asm volatile("{.reg .pred acc; setp.ne.b32 acc,%4,0;\n"
        "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5},acc;}\n"
        ::"r"(addr),"l"(a),"l"(b),"r"(spec),"r"(add),"r"(0):"memory");
}
__device__ __forceinline__ void drain(u32 addr,float* v){
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];\n"
        :"=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
         "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),"=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15])
        :"r"(addr):"memory");
}
__device__ __forceinline__ void wait(u32 bar,int phase){
    asm volatile("{ .reg .pred done; \n"
        "TM_WAIT: mbarrier.try_wait.parity.shared::cta.b64 done,[%0],%1;\n"
        "@!done bra TM_WAIT;\n}\n" ::"r"(bar),"r"(phase):"memory");
}
} // namespace tm_tile
