// Qwen BF16 RMSNorm and causal grouped-query attention, text-only.
kernel void text_rms(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]],
 device ushort* y [[buffer(2)]],constant Shape& s [[buffer(3)]],
 uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[4],inv;
    float sum=0.0f;
    for(uint i=tid*4;i<s.n;i+=512)for(uint j=0;j<4;j++){float v=bf(x[row*s.n+i+j]);sum+=v*v;}
    sum=simd_sum(sum);if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0)inv=precise::rsqrt((sums[0]+sums[1]+sums[2]+sums[3])/float(s.n)+1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<s.n;i+=128)y[row*s.n+i]=to_bf(rounded(bf(x[row*s.n+i])*inv)*bf(w[i]));
}
kernel void text_rope(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]],
 device const float* inv [[buffer(2)]],device ushort* y [[buffer(3)]],device const uint* starts [[buffer(4)]],constant Shape& s [[buffer(5)]],
 uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint base=(g.x*s.n+g.y)*128, dst=(g.y*s.m+g.x)*128;
    float sum=0.0f;
    for(uint j=0;j<4;j++){float v=bf(x[base+lane*4+j]);sum+=v*v;}
    float norm=precise::rsqrt(simd_sum(sum)/128.0f+1e-6f);
    for(uint j=lane;j<64;j+=32){
        float a=rounded(rounded(bf(x[base+j])*norm)*bf(w[j]));
        float b=rounded(rounded(bf(x[base+j+64])*norm)*bf(w[j+64]));
        float t=float(g.x-starts[g.x])*inv[j],c=cos(t),sn=sin(t);
        y[dst+j]=to_bf(a*c-b*sn);y[dst+j+64]=to_bf(b*c+a*sn);
    }
}
// Four query heads share one key/value head. Stable online softmax.
// No score matrix and no cross-token leakage from future keys.
kernel void text_causal(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],
 device const ushort* v [[buffer(2)]],device ushort* y [[buffer(3)]],
 device const uint* starts [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],
 uint lane [[thread_index_in_simdgroup]]) {
    uint t=g.x,h=g.y,kv=h/4,base=(h*s.m+t)*128;
    float4 a=float4(0),qq;
    for(uint j=0;j<4;j++)qq[j]=bf(q[base+lane*4+j]);
    float mx=-INFINITY,den=0.0f;
    for(uint i=starts[t];i<=t;i++){
        float dot=0.0f;
        for(uint j=0;j<4;j++)dot+=qq[j]*bf(k[(kv*s.m+i)*128+lane*4+j]);
        float score=simd_sum(dot)*0.08838834764831845f;
        float next=max(mx,score),alpha=fast::exp(mx-next),p=fast::exp(score-next);
        den=den*alpha+p;mx=next;
        for(uint j=0;j<4;j++)a[j]=a[j]*alpha+p*bf(v[(i*8+kv)*128+lane*4+j]);
    }
    for(uint j=0;j<4;j++)y[(t*32+h)*128+lane*4+j]=to_bf(a[j]/den);
}
kernel void text_add(device ushort* x [[buffer(0)]],device const ushort* y [[buffer(1)]],
 constant Shape& s [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i<s.m*s.n)x[i]=to_bf(bf(x[i])+bf(y[i]));
}
kernel void text_tap(device const ushort* x [[buffer(0)]],device float* taps [[buffer(1)]],
 constant Shape& s [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i<s.m*s.n)taps[(i/s.n)*s.n*5+s.k*s.n+i%s.n]=bf(x[i]);
}
kernel void connector_norm(device float* x [[buffer(0)]],device const float* mean [[buffer(1)]],
 device const float* sd [[buffer(2)]],constant Shape& s [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i<s.m*s.n)x[i]=(x[i]-mean[i%s.n])/sd[i%s.n];
}
kernel void connector_project(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],
 device const float* mean [[buffer(2)]],device const float* sd [[buffer(3)]],
 device const float* sink [[buffer(4)]],device float* y [[buffer(5)]],device const uint* starts [[buffer(6)]],constant Shape& s [[buffer(7)]],
 uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
 uint lane [[thread_index_in_simdgroup]]) {
    uint i=group*4+sg;if(i>=s.m*s.n)return;
    uint r=i/s.n,c=i%s.n;
    if(r==starts[r]){if(lane==0)y[i]=sink[c];return;}
    float a=0.0f;
    for(uint j=lane;j<s.k;j+=32)a+=x[r*s.k+j]*w[c*s.k+j];
    a=simd_sum(a);if(lane==0)y[i]=a*sd[c]+mean[c];
}
