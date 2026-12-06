// Text-to-image patch heads and Euler schedule. FP32 checkpoint heads
// intentionally remain FP32; only core input activations are BF16.
// One SIMD group per output, four independent outputs per group.
kernel void patch_input(device const float* sample [[buffer(0)]],
    device const float* weight [[buffer(1)]],device const float* bias [[buffer(2)]],
    device ushort* dest [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint i=group*4+sg;
    if(i>=s.m*5376)return;
    uint r=i/5376,c=i%5376;
    float sum=0.0f;
    for(uint k=lane;k<s.n;k+=32)
        sum+=rounded(sample[r*s.n+k])*weight[c*s.n+k];
    sum=simd_sum(sum);
    if(lane==0)dest[(r+s.k)*5376+c]=to_bf(sum+bias[c]);
}

// The core normalizer yields BF16; the last AdaLN is FP32.
kernel void final_norm(device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],device const float* mod [[buffer(2)]],
    device float* out [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[32],inv;
    float sum=0.0f;
    for(uint j=tid*4;j<5376;j+=512){
        for(uint a=0;a<4;a++){float v=bf(x[(r+s.k)*5376+j+a]);sum+=v*v;}
    }
    sum=simd_sum(sum);
    if(sg==0)sums[lane]=0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){float total=simd_sum(sums[lane]);if(lane==0)inv=precise::rsqrt(total/5376.0f+1e-5f);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<5376;j+=128){
        float norm=rounded(rounded(bf(x[(r+s.k)*5376+j])*inv)*bf(w[j]));
        out[r*5376+j]=norm*(1.0f+mod[5376+j])+mod[j];
    }
}

kernel void patch_output_euler(device const float* hidden [[buffer(0)]],
    device const float* weight [[buffer(1)]],device const float* bias [[buffer(2)]],
    device const float* factors [[buffer(3)]],device float* sample [[buffer(4)]],
    constant Shape& s [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint i=group*4+sg;
    if(i>=s.m*s.n)return;
    uint r=i/s.n,c=i%s.n;
    float sum=0.0f;
    for(uint k=lane;k<5376;k+=32)
        sum+=hidden[(r+s.k)*5376+k]*weight[c*5376+k];
    sum=simd_sum(sum);
    if(lane==0){
        float velocity=sum+bias[c], x=sample[i];
        float denoised=x+factors[0]*velocity;
        sample[i]=factors[1]*x+(1.0f-factors[1])*denoised;
    }
}

// Experimental middle-block residual reuse. Keep the source
// snapshots in BF16; reconstruct their difference in FP32 at use.
kernel void apply_middle_delta(device ushort* x [[buffer(0)]],
 device const ushort* first [[buffer(1)]],device const ushort* last [[buffer(2)]],
 constant Shape& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i<s.m){float delta=bf(last[i])-bf(first[i]);x[i]=to_bf(bf(x[i])+delta);}
}
