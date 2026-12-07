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

// 8 queries per SIMD group, 32 keys per online-softmax tile.
// Float32 dot products, online maxima, sums and value accumulators;
// only output is BF16. No quadratic score tensor in device memory.
// Fragment coordinate convention is the same as projection.metal.
kernel void attention_online(device const ushort* q [[buffer(0)]],
    device const ushort* k [[buffer(1)]],device const ushort* v [[buffer(2)]],
    device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D=128, BK=32;
    uint h=group.y,t0=group.x*8,base=h*s.m*D;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    threadgroup float p[8*BK], alpha[8], denom[8];
    simdgroup_matrix<float,8,8> qf[16], accum[16];
    #pragma clang loop unroll(full)
    for(uint d=0;d<16;d++){
        uint ix=base+(t0+fm)*D+d*8+fn;
        qf[d].thread_elements()[0]=(t0+fm<s.m)?bf(q[ix]):0.0f;
        qf[d].thread_elements()[1]=(t0+fm<s.m)?bf(q[ix+1]):0.0f;
        accum[d].thread_elements()[0]=0.0f;
        accum[d].thread_elements()[1]=0.0f;
    }
    // Each four consecutive lanes handle one softmax row.
    uint r=lane/4, c=lane%4;
    float rowmax=-INFINITY, rowsum=0.0f;
    for(uint start=0;start<s.m;start+=BK){
        simdgroup_matrix<float,8,8> score[4];
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            score[j].thread_elements()[0]=0.0f;score[j].thread_elements()[1]=0.0f;
        }
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                simdgroup_matrix<float,8,8> kk;
                uint key=start+j*8+fn;
                uint ix=base+key*D+d*8+fm;
                kk.thread_elements()[0]=key<s.m?bf(k[ix]):0.0f;
                kk.thread_elements()[1]=key+1<s.m?bf(k[ix+D]):0.0f;
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint col=j*8+fn;
            p[fm*BK+col]=(start+col<s.m)?score[j].thread_elements()[0]*0.08838834764831845f:-INFINITY;
            p[fm*BK+col+1]=(start+col+1<s.m)?score[j].thread_elements()[1]*0.08838834764831845f:-INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float mx=-INFINITY;
        #pragma clang loop unroll(full)
        for(uint j=0;j<8;j++)mx=max(mx,p[r*BK+c+j*4]);
        mx=max(mx,simd_shuffle_xor(mx,1));mx=max(mx,simd_shuffle_xor(mx,2));
        float next=max(rowmax,mx), a=fast::exp(rowmax-next);
        float sum=0.0f;
        #pragma clang loop unroll(full)
        for(uint j=0;j<8;j++){
            uint i=r*BK+c+j*4;
            float z=fast::exp(p[i]-next);p[i]=z;sum+=z;
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,2);
        rowsum=rowsum*a+sum;rowmax=next;
        if(c==0){alpha[r]=a;denom[r]=rowsum;}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            accum[d].thread_elements()[0]*=alpha[fm];
            accum[d].thread_elements()[1]*=alpha[fm];
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<float,8,8> pp;
            pp.thread_elements()[0]=p[fm*BK+j*8+fn];
            pp.thread_elements()[1]=p[fm*BK+j*8+fn+1];
            #pragma clang loop unroll(full)
            for(uint d=0;d<16;d++){
                simdgroup_matrix<float,8,8> vv;
                uint key=start+j*8+fm,ix=base+key*D+d*8+fn;
                vv.thread_elements()[0]=key<s.m?bf(v[ix]):0.0f;
                vv.thread_elements()[1]=key<s.m?bf(v[ix+1]):0.0f;
                simdgroup_multiply_accumulate(accum[d],pp,vv,accum[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(t0+fm<s.m){
        float inv=1.0f/denom[fm];
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            uint ix=((t0+fm)*s.n+h)*D+d*8+fn;
            out[ix]=to_bf(accum[d].thread_elements()[0]*inv);
            out[ix+1]=to_bf(accum[d].thread_elements()[1]*inv);
        }
    }
}

// Four query SIMD groups reuse one coalesced key/value tile.
// The 128-channel path uses 16-key tiles and base-2 softmax to
// reproduce reference rounding; the qualified VAE path retains 32 keys.
// SIMD fragment mapping and reduction order follow the MLX reference
// (Copyright 2024 Apple Inc., MIT; see third-party/MLX-LICENSE).
template<uint D,uint BK,bool Base2,bool RegisterProb=false,uint Pad=0,uint Groups=4,bool Ping=false,uint LoadTiles=1,bool Wide=false,typename QType=float,typename VType=float,uint QS=1,uint VS=1,uint PS=1,bool Prepacked=false,bool SkipRescale=false,typename Stage=ushort,bool StageTile=false,bool NativeStage=false,typename VStage=Stage,bool LaneStage=false,bool GlobalLane=false,bool DirectLane=false>
inline void attention_shared(device const ushort* q,device const ushort* k,
    device const ushort* v,device ushort* out,constant Shape& s,
    uint2 group,uint lane,uint sg,uint tid,
    threadgroup float* p,threadgroup float* alpha,threadgroup float* denom,
    threadgroup vec<Stage,4>* kstorage,threadgroup vec<VStage,4>* vstorage) {
    constexpr uint NC=BK/8;
    constexpr float scale=(D==128?0.08838834764831845f:0.125f)*(Base2?1.4426950408889634f:1.0f)/float(QS*QS);
    uint h=group.y%s.n,batch=group.y/s.n,t0=group.x*(Groups*8)+sg*8,base=group.y*s.m*D;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;

    simdgroup_matrix<QType,8,8> qf[D/8];
    simdgroup_matrix<float,8,8> accum[D/8];
    #pragma clang loop unroll(full)
    for(uint d=0;d<D/8;d++){
        uint ix=base+(t0+fm)*D+d*8+fn;
        qf[d].thread_elements()[0]=(t0+fm<s.m)?(Prepacked && QS!=1?QType(as_type<half>(q[ix])):QType(bf(q[ix])*float(QS))):QType(0);
        qf[d].thread_elements()[1]=(t0+fm<s.m)?(Prepacked && QS!=1?QType(as_type<half>(q[ix+1])):QType(bf(q[ix+1])*float(QS))):QType(0);
        accum[d].thread_elements()[0]=0.0f;
        accum[d].thread_elements()[1]=0.0f;
    }
    // Each four consecutive lanes handle one softmax row.
    uint r=lane/4, c=lane%4;
    float rowmax=-INFINITY, rowsum=0.0f;
    // Stage several tiles at once but retain the original 16-key
    // softmax and MMA ordering for each subtile.
    constexpr uint LOAD=BK*LoadTiles;
    for(uint chunk=0;chunk<s.m;chunk+=LOAD){
        uint bank=Ping?(chunk/LOAD)&1:0;
        threadgroup vec<Stage,4>* kvec=kstorage+bank*LOAD*(D+Pad)/4;
        threadgroup vec<VStage,4>* vvec=vstorage+bank*LOAD*(D+Pad)/4;
        if constexpr(!Ping && !DirectLane) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(DirectLane){
            static_assert(GlobalLane && LaneStage && LoadTiles==1);
        }else if constexpr(GlobalLane){
            uint packed_base=group.y*((s.m+15)/16*16)*D+chunk*D;
            for(uint i=tid;i<LOAD*D/4;i+=Groups*32){
                kvec[i]=as_type<float4>(uint4(reinterpret_cast<device const ushort4*>(k+packed_base)[i])<<16);
                vvec[i]=as_type<float4>(uint4(reinterpret_cast<device const ushort4*>(v+packed_base)[i])<<16);
            }
        }else if constexpr(LaneStage){
            static_assert(is_same<Stage,float>::value && is_same<VStage,float>::value && Pad==0);
            // Each pair is the exact native SIMD matrix lane fragment.
            // Pack once per shared key tile, then issue contiguous float2 reads.
            for(uint i=tid;i<LOAD*D/2;i+=Groups*32){
                uint l=i%32, tile=i/32, kd=tile%(D/8), kj=tile/(D/8);
                uint lm=(l/4&4)+(l/2%4),ln=(l/4&2)*2+(l%2)*2;
                uint kr=chunk+kj*8+ln, vr=chunk+kj*8+lm;
                ushort2 kv=ushort2(kr<s.m?k[base+kr*D+kd*8+lm]:0,kr+1<s.m?k[base+(kr+1)*D+kd*8+lm]:0);
                ushort2 vv=vr<s.m?*reinterpret_cast<device const ushort2*>(v+base+vr*D+kd*8+ln):ushort2(0);
                reinterpret_cast<threadgroup float2*>(kvec)[i]=as_type<float2>(uint2(kv)<<16);
                reinterpret_cast<threadgroup float2*>(vvec)[i]=as_type<float2>(uint2(vv)<<16);
            }
        }else if constexpr(is_same<Stage,float>::value){
            for(uint i=tid;i<LOAD*D/4;i+=Groups*32){
                uint key=i/(D/4),d=(i%(D/4))*4,ix=base+(chunk+key)*D+d;
                ushort4 kv=chunk+key<s.m?*reinterpret_cast<device const ushort4*>(k+ix):ushort4(0);
                ushort4 vv=chunk+key<s.m?*reinterpret_cast<device const ushort4*>(v+ix):ushort4(0);
                uint dest=StageTile?((key/8)*(D/8)+d/8)*16+(key%8)*2+(d%8)/4:key*((D+Pad)/4)+d/4;
                kvec[dest]=as_type<float4>(uint4(kv)<<16);
                vvec[dest]=as_type<float4>(uint4(vv)<<16);
            }
        }else if constexpr(is_same<VStage,float>::value){
            for(uint i=tid;i<LOAD*D/4;i+=Groups*32){
                uint key=i/(D/4),d=(i%(D/4))*4,ix=base+(chunk+key)*D+d;
                ushort4 kv=chunk+key<s.m?*reinterpret_cast<device const ushort4*>(k+ix):ushort4(0);
                ushort4 vv=chunk+key<s.m?*reinterpret_cast<device const ushort4*>(v+ix):ushort4(0);
                uint dest=key*((D+Pad)/4)+d/4;
                kvec[dest]=kv;vvec[dest]=as_type<float4>(uint4(vv)<<16);
            }
        }else if constexpr(Wide){
            for(uint i=tid;i<LOAD*D/8;i+=Groups*32){
                uint key=i/(D/8),d=(i%(D/8))*8;
                uint ix=base+(chunk+key)*D+d;
                uint4 kv=chunk+key<s.m?*reinterpret_cast<device const uint4*>(k+ix):uint4(0);
                uint4 vv=chunk+key<s.m?*reinterpret_cast<device const uint4*>(v+ix):uint4(0);
                *reinterpret_cast<threadgroup uint4*>(kvec+key*((D+Pad)/4)+d/4)=kv;
                *reinterpret_cast<threadgroup uint4*>(vvec+key*((D+Pad)/4)+d/4)=vv;
            }
        }else{
            for(uint i=tid;i<LOAD*D/4;i+=Groups*32){
                uint key=i/(D/4),d=(i%(D/4))*4;
                uint ix=base+(chunk+key)*D+d;
                ushort4 kv=chunk+key<s.m?*reinterpret_cast<device const ushort4*>(k+ix):ushort4(0);
                ushort4 vv=chunk+key<s.m?*reinterpret_cast<device const ushort4*>(v+ix):ushort4(0);
                kvec[key*((D+Pad)/4)+d/4]=kv;
                vvec[key*((D+Pad)/4)+d/4]=vv;
            }
        }
        if constexpr(!DirectLane) threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint sub=0;sub<LoadTiles && chunk+sub*BK<s.m;sub++){
        uint start=chunk+sub*BK;
        threadgroup Stage* kt=reinterpret_cast<threadgroup Stage*>(kvec)+sub*BK*(D+Pad);
        threadgroup VStage* vt=reinterpret_cast<threadgroup VStage*>(vvec)+sub*BK*(D+Pad);
        simdgroup_matrix<float,8,8> score[NC];
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++){
            score[j].thread_elements()[0]=0.0f;score[j].thread_elements()[1]=0.0f;
        }
        #pragma clang loop unroll(full)
        for(uint d=0;d<D/8;d++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                simdgroup_matrix<QType,8,8> kk;
                uint ix=(j*8+fn)*(D+Pad)+d*8+fm;
                if constexpr(DirectLane){
                    uint off=(group.y*((s.m+15)/16*16)+start)*D/2+(j*(D/8)+d)*32+lane;
                    float2 z=as_type<float2>(uint2(reinterpret_cast<device const ushort2*>(k)[off])<<16);
                    kk.thread_elements()[0]=z.x;kk.thread_elements()[1]=z.y;
                }else if constexpr(LaneStage){
                    float2 z=reinterpret_cast<threadgroup float2*>(kt)[(j*(D/8)+d)*32+lane];
                    kk.thread_elements()[0]=z.x;kk.thread_elements()[1]=z.y;
                }else if constexpr(NativeStage){
                    uint off=StageTile?(j*(D/8)+d)*64:j*8*(D+Pad)+d*8;
                    simdgroup_load(kk,kt+off,StageTile?8:D+Pad,ulong2(0),true);
                }else if constexpr(is_same<Stage,float>::value){
                    if constexpr(StageTile) ix=(j*(D/8)+d)*64+fn*8+fm;
                    kk.thread_elements()[0]=QType(kt[ix]);kk.thread_elements()[1]=QType(kt[ix+(StageTile?8:D+Pad)]);
                }else{
                kk.thread_elements()[0]=(Prepacked && QS!=1?QType(as_type<half>(kt[ix])):QType(bf(kt[ix])*float(QS)));
                kk.thread_elements()[1]=(Prepacked && QS!=1?QType(as_type<half>(kt[ix+D+Pad])):QType(bf(kt[ix+D+Pad])*float(QS)));}
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float rescale=0.0f;
        if constexpr(Base2){
            // Row reductions on the existing SIMD fragments: pairs of
            // adjacent columns, then the other pairs in the same row.
            float next=rowmax;
            for(uint j=0;j<NC;j++){
                uint col=start+j*8+fn;
                float a=col<s.m?score[j].thread_elements()[0]*scale:-INFINITY;
                float b=col+1<s.m?score[j].thread_elements()[1]*scale:-INFINITY;
                score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
                float z=max(a,b);z=max(z,simd_shuffle_xor(z,1));z=max(z,simd_shuffle_xor(z,8));
                next=max(next,z);
            }
            float a=fast::exp2(rowmax-next),sum=0.0f;
            for(uint j=0;j<NC;j++){
                float p0=fast::exp2(score[j].thread_elements()[0]-next);
                float p1=fast::exp2(score[j].thread_elements()[1]-next);
                if constexpr(RegisterProb){
                    score[j].thread_elements()[0]=p0;score[j].thread_elements()[1]=p1;
                }else{
                    p[fm*BK+j*8+fn]=p0;p[fm*BK+j*8+fn+1]=p1;
                }
                float z=p0+p1;z+=simd_shuffle_xor(z,1);z+=simd_shuffle_xor(z,8);
                sum+=z;
            }
            rowsum=fma(rowsum,a,sum);rowmax=next;
            if constexpr(RegisterProb) rescale=a;
            else if(fn==0){alpha[fm]=a;denom[fm]=rowsum;}
        }else{
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                uint col=j*8+fn;
                p[fm*BK+col]=(start+col<s.m)?score[j].thread_elements()[0]*scale:-INFINITY;
                p[fm*BK+col+1]=(start+col+1<s.m)?score[j].thread_elements()[1]*scale:-INFINITY;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float mx=-INFINITY;
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;j++)mx=max(mx,p[r*BK+c+j*4]);
            mx=max(mx,simd_shuffle_xor(mx,1));mx=max(mx,simd_shuffle_xor(mx,2));
            float next=max(rowmax,mx), a=fast::exp(rowmax-next);
            float sum=0.0f;
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;j++){
                uint i=r*BK+c+j*4;
                float z=fast::exp(p[i]-next);p[i]=z;sum+=z;
            }
            sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,2);
            rowsum=rowsum*a+sum;rowmax=next;
            if(c==0){alpha[r]=a;denom[r]=rowsum;}
        }
        if constexpr(!RegisterProb) simdgroup_barrier(mem_flags::mem_threadgroup);
        float a=RegisterProb?rescale:alpha[fm];
        if(!SkipRescale || !simd_all(a==1.0f)){
        #pragma clang loop unroll(full)
        for(uint d=0;d<D/8;d++){
            accum[d].thread_elements()[0]*=a;
            accum[d].thread_elements()[1]*=a;
        }
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++){
            simdgroup_matrix<VType,8,8> pp;
            if constexpr(RegisterProb) {
                pp.thread_elements()[0]=VType(score[j].thread_elements()[0]*float(PS));
                pp.thread_elements()[1]=VType(score[j].thread_elements()[1]*float(PS));
            }
            else {
                pp.thread_elements()[0]=VType(p[fm*BK+j*8+fn]*float(PS));
                pp.thread_elements()[1]=VType(p[fm*BK+j*8+fn+1]*float(PS));
            }
            #pragma clang loop unroll(full)
            for(uint d=0;d<D/8;d++){
                simdgroup_matrix<VType,8,8> vv;
                uint ix=(j*8+fm)*(D+Pad)+d*8+fn;
                if constexpr(DirectLane){
                    uint off=(group.y*((s.m+15)/16*16)+start)*D/2+(j*(D/8)+d)*32+lane;
                    float2 z=as_type<float2>(uint2(reinterpret_cast<device const ushort2*>(v)[off])<<16);
                    vv.thread_elements()[0]=z.x;vv.thread_elements()[1]=z.y;
                }else if constexpr(LaneStage){
                    float2 z=reinterpret_cast<threadgroup float2*>(vt)[(j*(D/8)+d)*32+lane];
                    vv.thread_elements()[0]=z.x;vv.thread_elements()[1]=z.y;
                }else if constexpr(NativeStage){
                    uint off=StageTile?(j*(D/8)+d)*64:j*8*(D+Pad)+d*8;
                    simdgroup_load(vv,vt+off,StageTile?8:D+Pad);
                }else if constexpr(is_same<VStage,float>::value){
                    if constexpr(StageTile) ix=(j*(D/8)+d)*64+fm*8+fn;
                    vv.thread_elements()[0]=VType(vt[ix]);vv.thread_elements()[1]=VType(vt[ix+1]);
                }else{
                vv.thread_elements()[0]=(Prepacked && VS!=1?VType(as_type<half>(vt[ix])):VType(bf(vt[ix])*float(VS)));
                vv.thread_elements()[1]=(Prepacked && VS!=1?VType(as_type<half>(vt[ix+1])):VType(bf(vt[ix+1])*float(VS)));}
                simdgroup_multiply_accumulate(accum[d],pp,vv,accum[d]);
            }
        }
        if constexpr(!RegisterProb) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    }
    if(t0+fm<s.m){
        float total=(RegisterProb?rowsum:denom[fm])*float(VS*PS);
        float inv=1.0f/total;
        #pragma clang loop unroll(full)
        for(uint d=0;d<D/8;d++){
            uint ix=((batch*s.m+t0+fm)*s.n+h)*D+d*8+fn;
            out[ix]=to_bf(Base2?accum[d].thread_elements()[0]/total:accum[d].thread_elements()[0]*inv);
            out[ix+1]=to_bf(Base2?accum[d].thread_elements()[1]/total:accum[d].thread_elements()[1]*inv);
        }
    }
}


// Each workgroup handles GROUPS*8 queries of one independent head/tile.
#define SHARED_ATTENTION_VARIANT(NAME,D,BK,BASE2,REG,PAD,GROUPS) \
kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]], \
 device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]], \
 uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float ps[GROUPS][8*BK],alphas[GROUPS][8],denoms[GROUPS][8]; \
 threadgroup ushort4 kvec[BK*(D+PAD)/4],vvec[BK*(D+PAD)/4]; \
 attention_shared<D,BK,BASE2,REG,PAD,GROUPS>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],kvec,vvec); \
}
#define SHARED_ATTENTION(NAME,D,BK,BASE2) SHARED_ATTENTION_VARIANT(NAME,D,BK,BASE2,false,0,4)
SHARED_ATTENTION(attention_shared4,128,16,true)
SHARED_ATTENTION_VARIANT(attention_register8_pad8,128,16,true,true,8,8)
#define ATTENTION_LOAD(NAME,PAD,GROUPS,TILES,WIDE) \
kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]], \
 device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]], \
 uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float ps[GROUPS][128],alphas[GROUPS][8],denoms[GROUPS][8]; \
 threadgroup uint4 kvec[TILES*16*(128+PAD)/8],vvec[TILES*16*(128+PAD)/8]; \
 attention_shared<128,16,true,true,PAD,GROUPS,false,TILES,WIDE>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],reinterpret_cast<threadgroup ushort4*>(kvec),reinterpret_cast<threadgroup ushort4*>(vvec)); \
}
ATTENTION_LOAD(attention_wide1_g8,8,8,1,true)
#define ATTENTION_FLOAT_STAGE_IMPL(NAME,GROUPS,PAD,PING,SKIP,TILE,NATIVE) \
kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]], \
 device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]], \
 uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float ps[GROUPS][128],alphas[GROUPS][8],denoms[GROUPS][8]; \
 threadgroup float4 kvec[(PING?2:1)*16*(128+PAD)/4],vvec[(PING?2:1)*16*(128+PAD)/4]; \
 attention_shared<128,16,true,true,PAD,GROUPS,PING,1,false,float,float,1,1,1,false,SKIP,float,TILE,NATIVE>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],kvec,vvec); \
}
#define ATTENTION_FLOAT_STAGE(NAME,GROUPS,PAD,PING,SKIP) ATTENTION_FLOAT_STAGE_IMPL(NAME,GROUPS,PAD,PING,SKIP,false,false)
ATTENTION_FLOAT_STAGE(attention_float_stage8_skip,8,8,false,true)
#ifdef NATIVE_GEMM_TUNING
// Two independent 8-row query tiles per SIMD group. Each K/V fragment
// is loaded once and consumed by both tiles; retain the reference K8
// accumulation and 16-key online-softmax order for each query.
template<uint Groups>
inline void attention_query_pair(device const ushort* q,device const ushort* k,
    device const ushort* v,device ushort* out,constant Shape& s,uint2 group,
    uint lane,uint sg,uint tid,threadgroup float4* ks,threadgroup float4* vs){
    constexpr uint D=128, LD=136, BK=16, NC=2, F=16;
    constexpr float scale=0.08838834764831845f*1.4426950408889634f;
    uint h=group.y%s.n,batch=group.y/s.n,base=group.y*s.m*D;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    uint t0=group.x*(Groups*16)+sg*16;
    simdgroup_matrix<float,8,8> qf[2][F],acc[2][F];
    float mx[2]={-INFINITY,-INFINITY},sum[2]={0.0f,0.0f};
    #pragma clang loop unroll(full)
    for(uint t=0;t<2;t++){
        uint row=t0+t*8+fm;
        #pragma clang loop unroll(full)
        for(uint d=0;d<F;d++){
            uint ix=base+row*D+d*8+fn;
            qf[t][d].thread_elements()[0]=row<s.m?bf(q[ix]):0.0f;
            qf[t][d].thread_elements()[1]=row<s.m?bf(q[ix+1]):0.0f;
            acc[t][d].thread_elements()[0]=0.0f;acc[t][d].thread_elements()[1]=0.0f;
        }
    }
    for(uint start=0;start<s.m;start+=BK){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<BK*D/4;i+=Groups*32){
            uint key=i/(D/4),col=(i%(D/4))*4,ix=base+(start+key)*D+col;
            ushort4 a=start+key<s.m?*reinterpret_cast<device const ushort4*>(k+ix):ushort4(0);
            ushort4 b=start+key<s.m?*reinterpret_cast<device const ushort4*>(v+ix):ushort4(0);
            ks[key*(LD/4)+col/4]=as_type<float4>(uint4(a)<<16);
            vs[key*(LD/4)+col/4]=as_type<float4>(uint4(b)<<16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* kt=reinterpret_cast<threadgroup float*>(ks);
        threadgroup float* vt=reinterpret_cast<threadgroup float*>(vs);
        simdgroup_matrix<float,8,8> score[2][NC];
        #pragma clang loop unroll(full)
        for(uint t=0;t<2;t++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                score[t][j].thread_elements()[0]=0.0f;score[t][j].thread_elements()[1]=0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for(uint d=0;d<F;d++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                simdgroup_matrix<float,8,8> kk;
                uint ix=(j*8+fn)*LD+d*8+fm;
                kk.thread_elements()[0]=kt[ix];kk.thread_elements()[1]=kt[ix+LD];
                simdgroup_multiply_accumulate(score[0][j],qf[0][d],kk,score[0][j]);
                simdgroup_multiply_accumulate(score[1][j],qf[1][d],kk,score[1][j]);
            }
        }
        #pragma clang loop unroll(full)
        for(uint t=0;t<2;t++){
            float next=mx[t];
            for(uint j=0;j<NC;j++){
                uint col=start+j*8+fn;
                float a=col<s.m?score[t][j].thread_elements()[0]*scale:-INFINITY;
                float b=col+1<s.m?score[t][j].thread_elements()[1]*scale:-INFINITY;
                score[t][j].thread_elements()[0]=a;score[t][j].thread_elements()[1]=b;
                float z=max(a,b);z=max(z,simd_shuffle_xor(z,1));z=max(z,simd_shuffle_xor(z,8));next=max(next,z);
            }
            float a=fast::exp2(mx[t]-next),zsum=0.0f;
            for(uint j=0;j<NC;j++){
                float p0=fast::exp2(score[t][j].thread_elements()[0]-next),p1=fast::exp2(score[t][j].thread_elements()[1]-next);
                score[t][j].thread_elements()[0]=p0;score[t][j].thread_elements()[1]=p1;
                float z=p0+p1;z+=simd_shuffle_xor(z,1);z+=simd_shuffle_xor(z,8);zsum+=z;
            }
            sum[t]=fma(sum[t],a,zsum);mx[t]=next;
            if(!simd_all(a==1.0f)){
                #pragma clang loop unroll(full)
                for(uint d=0;d<F;d++){
                    acc[t][d].thread_elements()[0]*=a;acc[t][d].thread_elements()[1]*=a;
                }
            }
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++){
            #pragma clang loop unroll(full)
            for(uint d=0;d<F;d++){
                simdgroup_matrix<float,8,8> vv;
                uint ix=(j*8+fm)*LD+d*8+fn;
                vv.thread_elements()[0]=vt[ix];vv.thread_elements()[1]=vt[ix+1];
                simdgroup_multiply_accumulate(acc[0][d],score[0][j],vv,acc[0][d]);
                simdgroup_multiply_accumulate(acc[1][d],score[1][j],vv,acc[1][d]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for(uint t=0;t<2;t++){
        uint row=t0+t*8+fm;
        if(row<s.m){
            #pragma clang loop unroll(full)
            for(uint d=0;d<F;d++){
                uint ix=((batch*s.m+row)*s.n+h)*D+d*8+fn;
                out[ix]=to_bf(acc[t][d].thread_elements()[0]/sum[t]);
                out[ix+1]=to_bf(acc[t][d].thread_elements()[1]/sum[t]);
            }
        }
    }
}
#define ATTENTION_QUERY_PAIR(NAME,GROUPS) \
 kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float4 ks[16*136/4],vs[16*136/4]; \
 attention_query_pair<GROUPS>(q,k,v,out,s,group,lane,sg,tid,ks,vs); \
 }
ATTENTION_QUERY_PAIR(attention_query_pair4,4)
ATTENTION_QUERY_PAIR(attention_query_pair8,8)
#define ATTENTION_LANE_STAGE(NAME,GROUPS,TILES,PING,GLOBAL,DIRECT) \
 kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float dummy[1]; \
 threadgroup float4 kvec[DIRECT?1:(PING?2:1)*TILES*16*128/4],vvec[DIRECT?1:(PING?2:1)*TILES*16*128/4]; \
 attention_shared<128,16,true,true,0,GROUPS,PING,TILES,false,float,float,1,1,1,false,true,float,false,false,float,true,GLOBAL,DIRECT>(q,k,v,out,s,group,lane,sg,tid,dummy,dummy,dummy,kvec,vvec); \
 }
ATTENTION_LANE_STAGE(attention_lane8,8,1,false,false,false)
ATTENTION_LANE_STAGE(attention_lane4,4,1,false,false,false)
ATTENTION_LANE_STAGE(attention_global_lane8,8,1,false,true,false)
ATTENTION_LANE_STAGE(attention_global_lane4,4,1,false,true,false)
ATTENTION_LANE_STAGE(attention_direct_lane8,8,1,false,true,true)
ATTENTION_LANE_STAGE(attention_direct_lane4,4,1,false,true,true)
// K/V packed into dead QKV storage, with padded final key tile.
kernel void attention_pack_lane(device const ushort* k [[buffer(0)]],device const ushort* v [[buffer(1)]],device ushort2* ko [[buffer(2)]],device ushort2* vo [[buffer(3)]],constant Shape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    uint padded=(s.m+15)/16*16, i=group.x*256+tid;
    if(i>=padded*64)return;
    uint l=i%32,tile=i/32,kd=tile%16,kj=tile/16;
    uint lm=(l/4&4)+(l/2%4),ln=(l/4&2)*2+(l%2)*2;
    uint kr=kj*8+ln,vr=kj*8+lm,base=group.y*s.m*128;
    uint dst=group.y*padded*64+i;
    ko[dst]=ushort2(kr<s.m?k[base+kr*128+kd*8+lm]:0,kr+1<s.m?k[base+(kr+1)*128+kd*8+lm]:0);
    vo[dst]=vr<s.m?*reinterpret_cast<device const ushort2*>(v+base+vr*128+kd*8+ln):ushort2(0);
}
#endif
#ifdef NATIVE_GEMM_TUNING
ATTENTION_FLOAT_STAGE(attention_float_stage8,8,8,false,false)
ATTENTION_FLOAT_STAGE(attention_float_stage4,4,8,false,false)
ATTENTION_FLOAT_STAGE(attention_float_stage8_pad0,8,0,false,false)
ATTENTION_FLOAT_STAGE_IMPL(attention_float_native8,8,8,false,true,false,true)
ATTENTION_FLOAT_STAGE_IMPL(attention_float_tile8,8,0,false,true,true,false)
ATTENTION_FLOAT_STAGE_IMPL(attention_float_tile_native8,8,0,false,true,true,true)
#endif

// A head is converted only when every original BF16 word survives
// the scaled FP16 round trip. Otherwise retain the original data.
// Q and K may be converted in place: each head has exclusive ownership.
kernel void attention_pack_checked(device const ushort4* q [[buffer(0)]],device const ushort4* k [[buffer(1)]],
 device ushort4* qo [[buffer(2)]],device ushort4* ko [[buffer(3)]],device uint* flags [[buffer(4)]],
 constant Shape& s [[buffer(5)]],uint h [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],
 uint lane [[thread_index_in_simdgroup]]) {
    uint count=s.m*32, start=h*count;
    bool good=true;
    for(uint i=tid;i<count;i+=256){
        float4 a=as_type<float4>(uint4(q[start+i])<<16);
        float4 b=as_type<float4>(uint4(k[start+i])<<16);
        float4 ar=float4(half4(a*1024.0f))*(1.0f/1024.0f);
        float4 br=float4(half4(b*1024.0f))*(1.0f/1024.0f);
        good=good && all(isfinite(a)) && all(isfinite(b))
            && all(as_type<uint4>(ar)==as_type<uint4>(a))
            && all(as_type<uint4>(br)==as_type<uint4>(b));
        if(!good)break;
    }
    bool pass=simd_all(good);
    threadgroup uint checks[8],accepted;
    if(lane==0)checks[sg]=pass?1:0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){
        uint ok=1;for(uint i=0;i<8;i++)ok&=checks[i];
        accepted=ok;flags[h]=ok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    for(uint i=tid;i<count;i+=256){
        uint j=start+i;
        ushort4 a=q[j],b=k[j];
        if(accepted){
            qo[j]=as_type<ushort4>(half4(as_type<float4>(uint4(a)<<16)*1024.0f));
            ko[j]=as_type<ushort4>(half4(as_type<float4>(uint4(b)<<16)*1024.0f));
        }else{qo[j]=a;ko[j]=b;}
    }
}
#ifdef NATIVE_GEMM_TUNING
// Independent 4096-vector chunks expose more parallelism than a
// single workgroup scanning an entire head. The flags are immutable
// between check and packing dispatches; only tile zero writes each
// final head flag. Preserve the old BF16 words for rejected heads.
kernel void attention_check_tiles(device const ushort4* q [[buffer(0)]],device const ushort4* k [[buffer(1)]],
 device uint* tiles [[buffer(2)]],constant Shape& s [[buffer(3)]],
 uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    uint count=s.m*32,nt=(count+4095)/4096,first=g.x*4096,end=min(first+4096,count);
    uint base=g.y*count;
    bool good=true;
    for(uint i=first+tid;i<end;i+=256){
        ushort4 qa=q[base+i],kb=k[base+i];
        ushort4 am=qa&ushort4(0x7fff),bm=kb&ushort4(0x7fff);
        // BF16 exponent -24..5, inclusive, becomes normal FP16
        // after multiplying by 1024. All seven fraction bits fit.
        // Rare values outside the normal range use the original
        // exact round-trip check, including FP16 subnormals.
        if(all((am==0)||((am>=0x3380)&&(am<=0x427f))) &&
           all((bm==0)||((bm>=0x3380)&&(bm<=0x427f)))) continue;
        float4 a=as_type<float4>(uint4(qa)<<16);
        float4 b=as_type<float4>(uint4(kb)<<16);
        float4 ar=float4(half4(a*1024.0f))*(1.0f/1024.0f);
        float4 br=float4(half4(b*1024.0f))*(1.0f/1024.0f);
        good=good && all(isfinite(a)) && all(isfinite(b))
            && all(as_type<uint4>(ar)==as_type<uint4>(a))
            && all(as_type<uint4>(br)==as_type<uint4>(b));
    }
    bool pass=simd_all(good);
    threadgroup uint checks[8];
    if(lane==0) checks[sg]=pass?1:0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){uint ok=1;for(uint i=0;i<8;i++)ok&=checks[i];tiles[g.y*nt+g.x]=ok;}
}
kernel void attention_pack_tiles(device const ushort4* q [[buffer(0)]],device const ushort4* k [[buffer(1)]],
 device ushort4* qo [[buffer(2)]],device ushort4* ko [[buffer(3)]],device const uint* tiles [[buffer(4)]],
 device uint* flags [[buffer(5)]],constant Shape& s [[buffer(6)]],
 uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint count=s.m*32,nt=(count+4095)/4096,first=g.x*4096,end=min(first+4096,count);
    threadgroup uint accepted;
    if(tid==0){
        uint ok=1;for(uint i=0;i<nt;i++)ok&=tiles[g.y*nt+i];accepted=ok;
        if(g.x==0)flags[g.y]=ok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base=g.y*count;
    for(uint i=first+tid;i<end;i+=256){
        uint j=base+i;ushort4 a=q[j],b=k[j];
        if(accepted){
            qo[j]=as_type<ushort4>(half4(as_type<float4>(uint4(a)<<16)*1024.0f));
            ko[j]=as_type<ushort4>(half4(as_type<float4>(uint4(b)<<16)*1024.0f));
        }else{qo[j]=a;ko[j]=b;}
    }
}
#endif
kernel void attention_checked_qk(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],
 device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],device const uint* flags [[buffer(4)]],
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) {
 threadgroup float ps[8][128],alphas[8][8],denoms[8][8];
 threadgroup uint4 kvec[16*136/8],vvec[16*136/8];
 if(flags[group.y]){
    attention_shared<128,16,true,true,8,8,false,1,true,half,float,1024,1,1,true>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],reinterpret_cast<threadgroup ushort4*>(kvec),reinterpret_cast<threadgroup ushort4*>(vvec));
 }else{
    attention_shared<128,16,true,true,8,8,false,1,true>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],reinterpret_cast<threadgroup ushort4*>(kvec),reinterpret_cast<threadgroup ushort4*>(vvec));
 }
}
#ifdef NATIVE_GEMM_TUNING
// Checked Q/K retains packed half operands; stage V as exact FP32 once
// per workgroup. Rejected heads use the current FP32 shared baseline.
kernel void attention_checked_qk_float_v(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],
 device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],device const uint* flags [[buffer(4)]],
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) {
 threadgroup float ps[8][128],alphas[8][8],denoms[8][8];
 threadgroup float4 kvec[16*136/4],vvec[16*136/4];
 if(flags[group.y]){
    attention_shared<128,16,true,true,8,8,false,1,false,half,float,1024,1,1,true,true,ushort,false,false,float>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],reinterpret_cast<threadgroup ushort4*>(kvec),vvec);
 }else{
    attention_shared<128,16,true,true,8,8,false,1,false,float,float,1,1,1,false,true,float>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],kvec,vvec);
 }
}
// Split dispatch avoids compiling both branches into one SIMD program.
#define CHECKED_SPLIT(NAME,HALF,VFLOAT,SKIP) \
 kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],device const uint* flags [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 if(bool(flags[group.y]) != HALF) return; \
 threadgroup float ps[8][128],alphas[8][8],denoms[8][8]; \
 threadgroup vec<conditional_t<HALF,ushort,float>,4> kvec[16*136/4]; \
 threadgroup vec<conditional_t<VFLOAT,float,ushort>,4> vvec[16*136/4]; \
 attention_shared<128,16,true,true,8,8,false,1,!VFLOAT,conditional_t<HALF,half,float>,float,HALF?1024:1,1,1,HALF,SKIP,conditional_t<HALF,ushort,float>,false,false,conditional_t<VFLOAT,float,ushort>>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],kvec,vvec); \
 }
CHECKED_SPLIT(attention_checked_half_split,true,false,true)
CHECKED_SPLIT(attention_checked_half_float_v_split,true,true,true)
CHECKED_SPLIT(attention_checked_fallback_split,false,true,true)
#endif
#ifdef NATIVE_GEMM_TUNING
#define ATTENTION_MIXED_IMPL(NAME,Q,V,QS,VS,PS,PACKED,BK,SKIP) \
kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]], \
 device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]], \
 uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float ps[8][128],alphas[8][8],denoms[8][8]; \
 threadgroup uint4 kvec[BK*136/8],vvec[BK*136/8]; \
 attention_shared<128,BK,true,true,8,8,false,1,true,Q,V,QS,VS,PS,PACKED,SKIP>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],reinterpret_cast<threadgroup ushort4*>(kvec),reinterpret_cast<threadgroup ushort4*>(vvec)); \
}
#define ATTENTION_MIXED(NAME,Q,V,QS,VS,PS,PACKED) ATTENTION_MIXED_IMPL(NAME,Q,V,QS,VS,PS,PACKED,16,false)
ATTENTION_MIXED(attention_half_qk,half,float,32,1,1,false)
ATTENTION_MIXED(attention_half_pv,float,half,1,16,256,false)
ATTENTION_MIXED(attention_half_both,half,half,32,16,256,false)

ATTENTION_MIXED(attention_prepacked_qk,half,float,32,1,1,true)
ATTENTION_MIXED(attention_prepacked_pv,float,half,1,16,256,true)
ATTENTION_MIXED(attention_prepacked_both,half,half,32,16,256,true)
ATTENTION_MIXED_IMPL(attention_skip_rescale,float,float,1,1,1,false,16,true)
ATTENTION_MIXED_IMPL(attention_key32,float,float,1,1,1,false,32,false)
ATTENTION_MIXED_IMPL(attention_key32_qk,half,float,32,1,1,true,32,false)
ATTENTION_MIXED_IMPL(attention_key32_skip,float,float,1,1,1,false,32,true)
kernel void attention_pack_half(device const ushort4* x [[buffer(0)]],device half4* y [[buffer(1)]],constant Shape& s [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if(i<s.m/4)y[i]=half4(as_type<float4>(uint4(x[i])<<16)*float(s.k));
}
SHARED_ATTENTION_VARIANT(attention_register4,128,16,true,true,0,4)
SHARED_ATTENTION_VARIANT(attention_register4_pad8,128,16,true,true,8,4)
SHARED_ATTENTION_VARIANT(attention_register4_pad16,128,16,true,true,16,4)
SHARED_ATTENTION_VARIANT(attention_register4_pad32,128,16,true,true,32,4)
SHARED_ATTENTION_VARIANT(attention_register2_pad8,128,16,true,true,8,2)
#define ATTENTION_PING(NAME,PAD,GROUPS) \
kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]], \
 device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]], \
 uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float ps[GROUPS][128],alphas[GROUPS][8],denoms[GROUPS][8]; \
 threadgroup ushort4 kvec[2*16*(128+PAD)/4],vvec[2*16*(128+PAD)/4]; \
 attention_shared<128,16,true,true,PAD,GROUPS,true>(q,k,v,out,s,group,lane,sg,tid,ps[sg],alphas[sg],denoms[sg],kvec,vvec); \
}
ATTENTION_PING(attention_ping4_pad8,8,4)
ATTENTION_PING(attention_ping8_pad8,8,8)
ATTENTION_PING(attention_ping8_pad0,0,8)
ATTENTION_PING(attention_ping8_pad16,16,8)
ATTENTION_LOAD(attention_load2_g8,8,8,2,false)
ATTENTION_LOAD(attention_load2_g4,8,4,2,false)
ATTENTION_LOAD(attention_load3_g8,8,8,3,false)
ATTENTION_LOAD(attention_load3_g4,8,4,3,false)
ATTENTION_LOAD(attention_wide2_g8,8,8,2,true)
ATTENTION_LOAD(attention_wide3_g8,8,8,3,true)
ATTENTION_LOAD(attention_wide2_g4,8,4,2,true)
#endif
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
