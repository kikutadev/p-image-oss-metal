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
