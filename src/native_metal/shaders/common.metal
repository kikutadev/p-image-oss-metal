// Model-specific G64 affine expansion and dense BF16 GEMM.
// SIMD fragment lane mapping follows Apple MLX (Copyright 2024 Apple Inc.,
// MIT; see third-party/MLX-LICENSE). No MLX code is linked or called.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf(ushort x) { return as_type<float>(uint(x) << 16); }
inline ushort to_bf(float x) {
    uint u=as_type<uint>(x);
    if ((u & 0x7fffffffU)>0x7f800000U) return ushort((u>>16)|0x40U);
    return ushort((u+0x7fffU+((u>>16)&1U))>>16);
}
struct Shape { uint m,n,k; };

