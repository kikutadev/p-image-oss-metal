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
// Keep per-SIMD register pressure unchanged while sharing K/V across
// more independent query tiles. The shared K/V allocation is constant.
ATTENTION_FLOAT_STAGE(attention_float_stage12_skip,12,8,false,true)
ATTENTION_FLOAT_STAGE(attention_float_stage16_skip,16,8,false,true)
ATTENTION_FLOAT_STAGE(attention_float_stage4,4,8,false,false)
ATTENTION_FLOAT_STAGE(attention_float_stage8_pad0,8,0,false,false)
ATTENTION_FLOAT_STAGE_IMPL(attention_float_native8,8,8,false,true,false,true)
ATTENTION_FLOAT_STAGE_IMPL(attention_float_tile8,8,0,false,true,true,false)
ATTENTION_FLOAT_STAGE_IMPL(attention_float_tile_native8,8,0,false,true,true,true)
#endif


#ifdef NATIVE_GEMM_TUNING
// One FP32 tile is reused after QK. Preserves the 16-key softmax order.
#define ATTENTION_REUSE_STAGE(NAME,GROUPS) \
kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float dummy[1]; \
 threadgroup float4 tile[16*136/4]; \
 attention_shared<128,16,true,true,8,GROUPS,false,1,false,float,float,1,1,1,false,true,float,false,false,float,false,false,false,true>(q,k,v,out,s,group,lane,sg,tid,dummy,dummy,dummy,tile,tile); \
}
ATTENTION_REUSE_STAGE(attention_reuse_stage8,8)
ATTENTION_REUSE_STAGE(attention_reuse_stage4,4)
#undef ATTENTION_REUSE_STAGE
#endif

#ifdef NATIVE_GEMM_TUNING
// Approximate online block omission; same FP32 QK and retained PV.
#define ATTENTION_DROP(NAME,BITS) \
kernel void NAME(device const ushort* q [[buffer(0)]],device const ushort* k [[buffer(1)]],device const ushort* v [[buffer(2)]],device ushort* out [[buffer(3)]],device uint* stats [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
 threadgroup float dummy[1]; \
 threadgroup float4 kvec[16*136/4],vvec[16*136/4]; \
 attention_shared<128,16,true,true,8,8,false,1,false,float,float,1,1,1,false,true,float,false,false,float,false,false,false,false,BITS>(q,k,v,out,s,group,lane,sg,tid,dummy,dummy,dummy,kvec,vvec,stats); \
}
ATTENTION_DROP(attention_drop8,8)
ATTENTION_DROP(attention_drop12,12)
ATTENTION_DROP(attention_drop16,16)
#undef ATTENTION_DROP
#endif
