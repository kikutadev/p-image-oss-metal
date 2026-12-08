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
