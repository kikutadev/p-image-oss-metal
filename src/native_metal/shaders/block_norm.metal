// P-Image-OSS core: fixed hidden width 5376, 56 heads of 128,
// 96 rotary dimensions, three modality tables per timestep.
// Shape: m=tokens, n=hidden/head count, k=modulation rows.
inline float rounded(float x) { return bf(to_bf(x)); }

kernel void rms_modulate(device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device const ushort* shift [[buffer(2)]],
    device const ushort* scale [[buffer(3)]],
    device const uint* rows [[buffer(4)]],
    device ushort* out [[buffer(5)]],constant Shape& s [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint threads [[threads_per_threadgroup]]) {
    threadgroup float sums[32], inv;
    float sum=0.0f;
    for(uint j=tid*4;j<s.n;j+=threads*4) {
        for(uint a=0;a<4 && j+a<s.n;a++){float v=bf(x[r*s.n+j+a]);sum+=v*v;}
    }
    sum=simd_sum(sum);
    if(sg==0)sums[lane]=0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){float total=simd_sum(sums[lane]);if(lane==0)inv=precise::rsqrt(total/float(s.n)+1e-5f);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint table=rows[r]*s.n;
    for(uint j=tid;j<s.n;j+=threads){
        float norm=rounded(rounded(bf(x[r*s.n+j])*inv)*bf(w[j]));
        float factor=rounded(1.0f+bf(scale[table+j]));
        out[r*s.n+j]=to_bf(rounded(norm*factor)+bf(shift[table+j]));
    }
}

kernel void gated_residual(device const ushort* x [[buffer(0)]],
    device const ushort* y [[buffer(1)]],device const ushort* gate [[buffer(2)]],
    device const uint* rows [[buffer(3)]],device ushort* out [[buffer(4)]],
    constant Shape& s [[buffer(5)]],uint i [[thread_position_in_grid]]) {
    if(i>=s.m*s.n)return;
    uint j=rows[i/s.n]*s.n+i%s.n;
    out[i]=to_bf(bf(x[i])+rounded(bf(y[i])*bf(gate[j])));
}

// Preserve the rounded residual before the second RMS reduction.
kernel void residual_rms_fused(device const ushort* x [[buffer(0)]],
 device const ushort* y [[buffer(1)]],device const ushort* gate [[buffer(2)]],
 device const ushort* w [[buffer(3)]],device const ushort* shift [[buffer(4)]],
 device const ushort* scale [[buffer(5)]],device const uint* rows [[buffer(6)]],
 device ushort* residual [[buffer(7)]],device ushort* out [[buffer(8)]],
 constant Shape& s [[buffer(9)]],uint r [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],
 uint lane [[thread_index_in_simdgroup]],uint threads [[threads_per_threadgroup]]) {
    threadgroup ushort local_row[5376];
    threadgroup float sums[32], inv;
    uint table=rows[r]*s.n, base=r*s.n;
    float sum=0.0f;
    for(uint j=tid*4;j<s.n;j+=threads*4) {
        for(uint a=0;a<4 && j+a<s.n;a++){
            uint c=j+a;
            ushort v=to_bf(bf(x[base+c])+rounded(bf(y[base+c])*bf(gate[table+c])));
            residual[base+c]=v;
            local_row[c]=v;
            float z=bf(v);sum+=z*z;
        }
    }
    sum=simd_sum(sum);
    if(sg==0)sums[lane]=0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0)sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){float total=simd_sum(sums[lane]);if(lane==0)inv=precise::rsqrt(total/float(s.n)+1e-5f);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=tid;j<s.n;j+=threads){
        float norm=rounded(rounded(bf(local_row[j])*inv)*bf(w[j]));
        float factor=rounded(1.0f+bf(scale[table+j]));
        out[base+j]=to_bf(rounded(norm*factor)+bf(shift[table+j]));
    }
}

// Q4: [token, head, q/k/v, channel]; publisher BF16: [token, q/k/v, head, channel].
// s.k is the stride between Q, K and V for the same head.
template<bool HalfQK>
inline void qkv_norm_rope_impl(device const ushort* qkv,
    device const ushort* qn,device const ushort* kn,
    device const ushort* cosine,device const ushort* sine,
    device ushort* q,device ushort* k,device ushort* v,
    constant Shape& s,uint2 group,
    uint lane) {
    uint t=group.x,h=group.y,stride=s.k;
    uint base=t*s.n*384+h*(stride==128?384:128);
    float qs=0.0f,ks=0.0f;
    for(uint j=0;j<4;j++){
        float a=bf(qkv[base+lane*4+j]), b=bf(qkv[base+stride+lane*4+j]);
        qs+=a*a;ks+=b*b;
    }
    float qi=precise::rsqrt(simd_sum(qs)/128.0f+1e-5f);
    float ki=precise::rsqrt(simd_sum(ks)/128.0f+1e-5f);
    uint dst=(h*s.m+t)*128;
    for(uint d=lane*4;d<lane*4+4;d++){
        float a=rounded(rounded(bf(qkv[base+d])*qi)*bf(qn[d]));
        float b=rounded(rounded(bf(qkv[base+stride+d])*ki)*bf(kn[d]));
        if(d<96){
            uint j=(d+48)%96;
            float ar=rounded(rounded(bf(qkv[base+j])*qi)*bf(qn[j]));
            float br=rounded(rounded(bf(qkv[base+stride+j])*ki)*bf(kn[j]));
            float c=bf(cosine[t*96+d]),sn=bf(sine[t*96+d])*(d<48?-1.0f:1.0f);
            a=rounded(rounded(a*c)+rounded(ar*sn));
            b=rounded(rounded(b*c)+rounded(br*sn));
        }
        if constexpr(HalfQK){
            q[dst+d]=as_type<ushort>(half(bf(to_bf(a))*32.0f));
            k[dst+d]=as_type<ushort>(half(bf(to_bf(b))*32.0f));
        }else{q[dst+d]=to_bf(a);k[dst+d]=to_bf(b);}v[dst+d]=qkv[base+2*stride+d];
    }
}

kernel void qkv_norm_rope(device const ushort* qkv [[buffer(0)]],
    device const ushort* qn [[buffer(1)]],device const ushort* kn [[buffer(2)]],
    device const ushort* cosine [[buffer(3)]],device const ushort* sine [[buffer(4)]],
    device ushort* q [[buffer(5)]],device ushort* k [[buffer(6)]],device ushort* v [[buffer(7)]],
    constant Shape& s [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {qkv_norm_rope_impl<false>(qkv,qn,kn,cosine,sine,q,k,v,s,group,lane);}
#ifdef NATIVE_GEMM_TUNING
kernel void qkv_norm_rope_half(device const ushort* qkv [[buffer(0)]],
    device const ushort* qn [[buffer(1)]],device const ushort* kn [[buffer(2)]],
    device const ushort* cosine [[buffer(3)]],device const ushort* sine [[buffer(4)]],
    device ushort* q [[buffer(5)]],device ushort* k [[buffer(6)]],device ushort* v [[buffer(7)]],
    constant Shape& s [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {qkv_norm_rope_impl<true>(qkv,qn,kn,cosine,sine,q,k,v,s,group,lane);}
#endif


// Each SIMD group owns a token/head pair; no threadgroup synchronization.
#ifdef NATIVE_GEMM_TUNING
template<bool Shuffle>
inline void qkv_grouped_impl(device const ushort* qkv,device const ushort* qn,device const ushort* kn,
 device const ushort* cosine,device const ushort* sine,device ushort* q,device ushort* k,device ushort* v,
 constant Shape& s,uint2 group,uint lane){
    if(group.x>=s.m)return;
    if constexpr(!Shuffle){
        qkv_norm_rope_impl<false>(qkv,qn,kn,cosine,sine,q,k,v,s,group,lane);
    }else{
        uint t=group.x,h=group.y,stride=s.k,d0=lane*4;
        uint base=t*s.n*384+h*(stride==128?384:128);
        ushort4 qa=*reinterpret_cast<device const ushort4*>(qkv+base+d0);
        ushort4 ka=*reinterpret_cast<device const ushort4*>(qkv+base+stride+d0);
        float4 a=as_type<float4>(uint4(qa)<<16),b=as_type<float4>(uint4(ka)<<16);
        float qs=0.0f,ks=0.0f;
        for(uint j=0;j<4;j++){qs+=a[j]*a[j];ks+=b[j]*b[j];}
        float qi=precise::rsqrt(simd_sum(qs)/128.0f+1e-5f);
        float ki=precise::rsqrt(simd_sum(ks)/128.0f+1e-5f);
        for(uint j=0;j<4;j++){
            a[j]=rounded(rounded(a[j]*qi)*bf(qn[d0+j]));
            b[j]=rounded(rounded(b[j]*ki)*bf(kn[d0+j]));
        }
        // Split-half rotary partners are exactly twelve lanes away.
        // All lanes participate in the shuffle, including nonrotary lanes.
        uint partner=lane<12?lane+12:(lane<24?lane-12:lane);
        float4 ar=simd_shuffle(a,partner),br=simd_shuffle(b,partner);
        ushort4 qo,ko;
        for(uint j=0;j<4;j++){
            uint d=d0+j;
            if(d<96){
                float c=bf(cosine[t*96+d]),sn=bf(sine[t*96+d])*(d<48?-1.0f:1.0f);
                a[j]=rounded(rounded(a[j]*c)+rounded(ar[j]*sn));
                b[j]=rounded(rounded(b[j]*c)+rounded(br[j]*sn));
            }
            qo[j]=to_bf(a[j]);ko[j]=to_bf(b[j]);
        }
        uint dst=(h*s.m+t)*128+d0;
        *reinterpret_cast<device ushort4*>(q+dst)=qo;
        *reinterpret_cast<device ushort4*>(k+dst)=ko;
        *reinterpret_cast<device ushort4*>(v+dst)=*reinterpret_cast<device const ushort4*>(qkv+base+2*stride+d0);
    }
}
#define QKV_GROUP(NAME,G,SHUFFLE) \
kernel void NAME(device const ushort* qkv [[buffer(0)]],device const ushort* qn [[buffer(1)]],device const ushort* kn [[buffer(2)]],device const ushort* cosine [[buffer(3)]],device const ushort* sine [[buffer(4)]],device ushort* q [[buffer(5)]],device ushort* k [[buffer(6)]],device ushort* v [[buffer(7)]],constant Shape& s [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){ \
 qkv_grouped_impl<SHUFFLE>(qkv,qn,kn,cosine,sine,q,k,v,s,uint2(group.x*G+sg,group.y),lane); \
}
QKV_GROUP(qkv_group4,4,false)
QKV_GROUP(qkv_group8,8,false)
QKV_GROUP(qkv_shuffle4,4,true)
QKV_GROUP(qkv_shuffle8,8,true)
#undef QKV_GROUP
#endif
