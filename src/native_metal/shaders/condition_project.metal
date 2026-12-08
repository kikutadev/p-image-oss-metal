SHARED_ATTENTION(vae_attention,64,32,false)

// Small text-only condition projection. Accumulate in FP32 and round
// after adding the BF16 bias, rather than rounding the dot beforehand.
kernel void condition_project(device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],device const ushort* bias [[buffer(2)]],
    device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint i=group*4+sg;
    if(i>=s.m*s.n)return;
    uint r=i/s.n,c=i%s.n;
    float sum=0.0f;
    for(uint k=lane;k<s.k;k+=32)sum+=bf(x[r*s.k+k])*bf(w[c*s.k+k]);
    sum=simd_sum(sum);
    if(lane==0)out[i]=to_bf(sum+bf(bias[c]));
}
