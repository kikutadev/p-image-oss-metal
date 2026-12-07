// Decoder residuals are FP32; projection outputs are BF16 except
// the initial embeddings and final pixel projection.
kernel void vae_rms(device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],device ushort* out [[buffer(2)]],
    constant Shape& s [[buffer(3)]],uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[4],inv;
    float sum=0.0f;
    for(uint j=tid*4;j<s.n;j+=512)
        for(uint a=0;a<4;a++){float v=x[r*s.n+j+a];sum+=v*v;}
    sum=simd_sum(sum);if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0)inv=precise::rsqrt((sums[0]+sums[1]+sums[2]+sums[3])/float(s.n)+1e-5f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<s.n;j+=128)out[r*s.n+j]=to_bf(x[r*s.n+j]*inv*bf(w[j]));
}

kernel void vae_qkv_rope(device const ushort* qkv [[buffer(0)]],
    device const float* cosine [[buffer(1)]],device const float* sine [[buffer(2)]],
    device ushort* q [[buffer(3)]],device ushort* k [[buffer(4)]],device ushort* v [[buffer(5)]],
    constant Shape& s [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D=64;
    uint t=group.x,h=group.y%s.n,batch=group.y/s.n;
    uint base=((batch*s.m+t)*s.n+h)*3*D;
    float a0=bf(qkv[base+lane*2]),a1=bf(qkv[base+lane*2+1]);
    float b0=bf(qkv[base+D+lane*2]),b1=bf(qkv[base+D+lane*2+1]);
    float qi=precise::rsqrt(simd_sum(a0*a0+a1*a1)/64.0f+1e-5f);
    float ki=precise::rsqrt(simd_sum(b0*b0+b1*b1)/64.0f+1e-5f);
    uint dst=(group.y*s.m+t)*D;
    for(uint d=lane*2;d<lane*2+2;d++){
        float a=bf(qkv[base+d])*qi,b=bf(qkv[base+D+d])*ki;
        if(d<48){
            uint j=(d+24)%48;
            float ar=bf(qkv[base+j])*qi,br=bf(qkv[base+D+j])*ki;
            float c=cosine[t*48+d],sn=sine[t*48+d]*(d<24?-1.0f:1.0f);
            a=a*c+ar*sn;b=b*c+br*sn;
        }
        q[dst+d]=to_bf(a);k[dst+d]=to_bf(b);v[dst+d]=qkv[base+2*D+d];
    }
}
kernel void vae_residual(device float* x [[buffer(0)]],device const ushort* y [[buffer(1)]],
    device const ushort* scale [[buffer(2)]],constant Shape& s [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if(i<s.m*s.n)x[i]=x[i]+bf(y[i])*bf(scale[i%s.n]);
}
// Preserve the committed layer input until the command completes. The
// second residual may update the tentative output in place.
kernel void vae_residual_to(device const float* x [[buffer(0)]],device const ushort* y [[buffer(1)]],
    device const ushort* scale [[buffer(2)]],device float* out [[buffer(3)]],
    constant Shape& s [[buffer(4)]],uint i [[thread_position_in_grid]]) {
    if(i<s.m*s.n)out[i]=x[i]+bf(y[i])*bf(scale[i%s.n]);
}
kernel void vae_layer_norm(device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],device const ushort* bias [[buffer(2)]],
    device float* out [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[4],mean,inv;
    float sum=0.0f;
    for(uint j=tid;j<s.n;j+=128)sum+=x[r*s.n+j];
    sum=simd_sum(sum);if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0)mean=(sums[0]+sums[1]+sums[2]+sums[3])/float(s.n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=0.0f;
    for(uint j=tid;j<s.n;j+=128){float d=x[r*s.n+j]-mean;sum+=d*d;}
    sum=simd_sum(sum);if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0)inv=precise::rsqrt((sums[0]+sums[1]+sums[2]+sums[3])/float(s.n)+1e-5f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<s.n;j+=128)out[r*s.n+j]=(x[r*s.n+j]-mean)*inv*bf(w[j])+bf(bias[j]);
}
kernel void vae_registers(device const float* x [[buffer(0)]],device const ushort* reg [[buffer(1)]],
    device float* out [[buffer(2)]],constant Shape& s [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    // m=batch count, n=spatial tokens, k=width.
    if(i>=s.m*(s.n+5)*s.k)return;
    uint row=i/s.k,d=i%s.k,t=row%(s.n+5),b=row/(s.n+5);
    out[i]=t<s.n?x[(b*s.n+t)*s.k+d]:t<s.n+4?bf(reg[(t-s.n)*s.k+d]):0.0f;
}
