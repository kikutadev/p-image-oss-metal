#ifdef NATIVE_GEMM_TUNING
// Preserve scalar FMA and ties-to-even BF16 rounding, but issue aligned
// vector stores. G64 means every packed uint begins at an 8-word boundary.
inline ushort4 bf4(float4 x){
    uint4 u=as_type<uint4>(x);
    uint4 rounded=(u+0x7fffU+((u>>16)&1U))>>16;
    return ushort4(select(rounded,(u>>16)|0x40U,(u&0x7fffffffU)>0x7f800000U));
}
kernel void expand_g64_vector(device const uint* packed [[buffer(0)]],
    device const ushort* scale [[buffer(1)]],device const ushort* bias [[buffer(2)]],
    device ushort4* out [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if(i>=s.n*(s.k/8)) return;
    uint g=i/8,w=packed[i];
    float4 a=bf(scale[g]),b=bf(bias[g]);
    out[2*i]=bf4(fma(float4((uint4(w)>>uint4(0,4,8,12))&15U),a,b));
    out[2*i+1]=bf4(fma(float4((uint4(w)>>uint4(16,20,24,28))&15U),a,b));
}
#endif

