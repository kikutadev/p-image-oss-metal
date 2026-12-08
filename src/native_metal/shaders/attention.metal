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
template<uint D,uint BK,bool Base2,bool RegisterProb=false,uint Pad=0,uint Groups=4,bool Ping=false,uint LoadTiles=1,bool Wide=false,typename QType=float,typename VType=float,uint QS=1,uint VS=1,uint PS=1,bool Prepacked=false,bool SkipRescale=false,typename Stage=ushort,bool StageTile=false,bool NativeStage=false,typename VStage=Stage,bool LaneStage=false,bool GlobalLane=false,bool DirectLane=false,bool ReuseStage=false,uint DropBits=0>
inline void attention_shared(device const ushort* q,device const ushort* k,
    device const ushort* v,device ushort* out,constant Shape& s,
    uint2 group,uint lane,uint sg,uint tid,
    threadgroup float* p,threadgroup float* alpha,threadgroup float* denom,
    threadgroup vec<Stage,4>* kstorage,threadgroup vec<VStage,4>* vstorage,device uint* dropped_tiles=nullptr) {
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
    uint dropped=0;
    static_assert(DropBits==0 || (Base2 && RegisterProb && !ReuseStage));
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
                if constexpr(!ReuseStage) vvec[dest]=as_type<float4>(uint4(vv)<<16);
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
        // QK no longer reads shared storage. Reuse the same tile for V.
        // The second barrier below prevents PV reading a partially loaded tile.
        if constexpr(ReuseStage){
            static_assert(LoadTiles==1 && !Ping && !StageTile && is_same<Stage,float>::value && is_same<VStage,float>::value);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint i=tid;i<BK*D/4;i+=Groups*32){
                uint key=i/(D/4),d=(i%(D/4))*4,ix=base+(start+key)*D+d;
                ushort4 vv=start+key<s.m?*reinterpret_cast<device const ushort4*>(v+ix):ushort4(0);
                vvec[key*((D+Pad)/4)+d/4]=as_type<float4>(uint4(vv)<<16);
            }
        }
        float rescale=0.0f;
        if constexpr(Base2){
            // Row reductions on the existing SIMD fragments: pairs of
            // adjacent columns, then the other pairs in the same row.
            float next=DropBits? -INFINITY : rowmax;
            for(uint j=0;j<NC;j++){
                uint col=start+j*8+fn;
                float a=col<s.m?score[j].thread_elements()[0]*scale:-INFINITY;
                float b=col+1<s.m?score[j].thread_elements()[1]*scale:-INFINITY;
                score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
                float z=max(a,b);z=max(z,simd_shuffle_xor(z,1));z=max(z,simd_shuffle_xor(z,8));
                next=max(next,z);
            }
            // Research-only: discard a complete 16-key contribution if
            // every query row already has a much larger running maximum.
            // All lanes agree; no threadgroup barrier is skipped.
            if constexpr(DropBits>0){
                if(simd_all(isfinite(rowmax) && next < rowmax-float(DropBits))){
                    dropped++;
                    continue;
                }
                next=max(next,rowmax);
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
        if constexpr(ReuseStage) threadgroup_barrier(mem_flags::mem_threadgroup);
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
    if constexpr(DropBits>0){
        if(lane==0) dropped_tiles[(group.y*((s.m+Groups*8-1)/(Groups*8))+group.x)*Groups+sg]=dropped;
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
