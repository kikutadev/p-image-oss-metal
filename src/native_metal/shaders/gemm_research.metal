#ifdef NATIVE_GEMM_TUNING
// Physical layout remains the qualified 8-element tile; consume more
// than one reduction tile per shared-memory staging iteration.
#define GEMM_TILE8_STAGE(NAME,BK,PING) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[(PING?2:1)*64*(BK+8)/8],bv[(PING?2:1)*64*(BK+8)/8]; \
 gemm<64,64,BK,half,ushort,false,4,true,false,8,half,half,half,1,half,true,false,false,PING,true,0,true,false,false,false,2,2,true,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_TILE8_STAGE(gemm_tile8_stage8_ping,8,true)
GEMM_TILE8_STAGE(gemm_tile8_stage16,16,false)
GEMM_TILE8_STAGE(gemm_tile8_stage16_ping,16,true)
GEMM_TILE8_STAGE(gemm_tile8_stage32,32,false)

// Reorder a physical 64x8 packed tile into 64 lane-major vectors.
// Each half2 word is exactly one of the four MMA operand fragments
// used by that lane. No replication in memory; no arithmetic change.
template<bool B>
inline void fragment_pack(device const half* src,device uint4* dst,constant Shape& s,uint id){
    uint count=((s.m+63)/64)*(s.k/8)*64;
    if(id>=count)return;
    uint lane=id%32,side=(id/32)%2,tile=id/64;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    device const half* data=src+tile*512;
    uint4 out;
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        uint r=side*8+(B?fn:fm)+i*16;
        half2 z=B?half2(data[r*8+fm],data[(r+1)*8+fm]):*reinterpret_cast<device const half2*>(data+r*8+fn);
        out[i]=as_type<uint>(z);
    }
    dst[id]=out;
}
kernel void fragment_pack_a(device const half* src [[buffer(0)]],device uint4* dst [[buffer(1)]],constant Shape& s [[buffer(2)]],uint id [[thread_position_in_grid]]){fragment_pack<false>(src,dst,s,id);}
kernel void fragment_pack_b(device const half* src [[buffer(0)]],device uint4* dst [[buffer(1)]],constant Shape& s [[buffer(2)]],uint id [[thread_position_in_grid]]){fragment_pack<true>(src,dst,s,id);}
// Register lookahead with one barrier per K8, alternating shared banks.
#define GEMM_LOOKAHEAD(NAME,WHEN,PAD) \
 kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[2*64*(8+PAD)/8],bv[2*64*(8+PAD)/8]; \
 gemm<64,64,8,half,ushort,false,4,true,false,PAD,half,half,half,1,half,true,false,false,true,true,0,true,false,false,false,2,2,true,true,0,WHEN>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
 }
GEMM_LOOKAHEAD(gemm_lookahead_before,1,8)
GEMM_LOOKAHEAD(gemm_lookahead_after,2,8)
GEMM_LOOKAHEAD(gemm_lookahead_fragments,3,8)
GEMM_LOOKAHEAD(gemm_lookahead_pad0,2,0)

// Larger output workgroups reuse the existing physical 64-row tiles.
#define GEMM_TILE8_RECT(NAME,BM,BN,GM,GN,STRIPE) \
 kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[BM*16/8],bv[BN*16/8]; \
 gemm<BM,BN,8,half,ushort,false,STRIPE,true,false,8,half,half,half,1,half,true,false,false,false,true,0,true,false,false,false,GM,GN,true,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
 }
GEMM_TILE8_RECT(gemm_tile8_rect128_64_g8,128,64,4,2,4)
GEMM_TILE8_RECT(gemm_tile8_rect64_128_g8,64,128,2,4,4)
GEMM_TILE8_RECT(gemm_tile8_rect128_64_g4,128,64,2,2,4)
GEMM_TILE8_RECT(gemm_tile8_rect64_128_g4,64,128,2,2,4)
GEMM_TILE8_RECT(gemm_tile8_g8_m,64,64,4,2,4)
GEMM_TILE8_RECT(gemm_tile8_g8_n,64,64,2,4,4)
GEMM_TILE8_RECT(gemm_tile8_g4_m,64,64,4,1,4)
GEMM_TILE8_RECT(gemm_tile8_g4_n,64,64,1,4,4)
GEMM_TILE8_RECT(gemm_tile8_g16,64,64,4,4,4)

#define GEMM_TILE8_ACCESS(NAME,DIRECT,CONTIG,NATIVE,STRIPE,PAD) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[64*(8+PAD)/8],bv[64*(8+PAD)/8]; \
 gemm<64,64,8,half,ushort,false,STRIPE,true,CONTIG,PAD,half,half,half,1,half,true,false,NATIVE,false,true,DIRECT,true,false,false,false,2,2,true,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_TILE8_ACCESS(gemm_tile8_direct_a,1,false,false,4,8)
GEMM_TILE8_ACCESS(gemm_tile8_direct_b,2,false,false,4,8)
GEMM_TILE8_ACCESS(gemm_tile8_direct_ab,3,false,false,4,8)
GEMM_TILE8_ACCESS(gemm_tile8_native,0,true,true,4,8)
GEMM_TILE8_ACCESS(gemm_tile8_stripe8,0,false,false,8,8)
GEMM_TILE8_ACCESS(gemm_tile8_stripe16,0,false,false,16,8)

GEMM_TILE8_ACCESS(gemm_tile8_pad0,0,false,false,4,0)
GEMM_TILE8_ACCESS(gemm_tile8_pad16,0,false,false,4,16)
GEMM_TILE8_ACCESS(gemm_tile8_pad24,0,false,false,4,24)

// Retain qualified GEMM scheduling; change only fragment access.
#define GEMM_PAIR(NAME,PAIR,PAD) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[64*(8+PAD)/8],bv[64*(8+PAD)/8]; \
 gemm<64,64,8,half,ushort,false,4,true,false,PAD,half,half,half,1,half,true,false,false,false,true,0,true,false,false,false,2,2,true,true,PAIR>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_PAIR(gemm_pair_a,1,8)
GEMM_PAIR(gemm_pair_b,2,8)
GEMM_PAIR(gemm_pair_store,4,8)
GEMM_PAIR(gemm_pair_all,7,8)
GEMM_PAIR(gemm_pair_all_pad0,7,0)

// FC1 gate and value use distinct physical weight tiles. Keep the
// BF16 rounding before SiLU and multiplication, but emit only hidden.
kernel void gemm_gate_tiled_half(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],
 device ushort* y [[buffer(2)]],device const ushort* table [[buffer(3)]],
 device const float* sa [[buffer(4)]],device const float* sb [[buffer(5)]],
 constant Shape& s [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 threadgroup uint4 av[128],bv[128];
 gemm<64,64,8,half,ushort,false,4,true,false,8,half,half,half,1,half,true,false,false,false,true,0,true,true,false,false,2,2,true,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb,nullptr,table);
}

#define GEMM_Q4_IMPL(NAME,BM,BN,BK,PING,LUT) \
kernel void NAME(device const ushort* x [[buffer(0)]],device const uint* packed [[buffer(1)]], \
 device const ushort* scales [[buffer(2)]],device const ushort* biases [[buffer(3)]], \
 device ushort* y [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup ushort4 av[(PING?2:1)*BM*(BK+8)/4],bv[(PING?2:1)*BN*(BK+8)/4]; \
 gemm<BM,BN,BK,ushort,ushort,false,4,true,false,8,ushort,ushort,float,1,ushort,false,false,false,PING,false,0,false,false,true,LUT>(x,nullptr,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv),nullptr,nullptr,nullptr,nullptr,packed,scales,biases); \
}
#define GEMM_Q4(NAME,BM,BN,BK,PING) GEMM_Q4_IMPL(NAME,BM,BN,BK,PING,false)
kernel void q4_group_lut(device const ushort* scale [[buffer(0)]],device const ushort* bias [[buffer(1)]],
 device ushort* lut [[buffer(2)]],constant Shape& s [[buffer(3)]],uint g [[thread_position_in_grid]]){
    if(g>=s.n*(s.k/64))return;
    float a=bf(scale[g]),b=bf(bias[g]);
    for(uint j=0;j<16;j++)lut[g*16+j]=to_bf(fma(float(j),a,b));
}
GEMM_Q4_IMPL(gemm_q4_lut_8,64,64,8,false,true)
GEMM_Q4_IMPL(gemm_q4_lut_16,64,64,16,false,true)
GEMM_Q4_IMPL(gemm_q4_lut_32,64,64,32,false,true)
GEMM_Q4_IMPL(gemm_q4_lut_64,64,64,64,false,true)
GEMM_Q4_IMPL(gemm_q4_lut_16_ping,64,64,16,true,true)
GEMM_Q4(gemm_q4_64_64_8,64,64,8,false)
GEMM_Q4(gemm_q4_64_64_16,64,64,16,false)
GEMM_Q4(gemm_q4_64_64_32,64,64,32,false)
GEMM_Q4(gemm_q4_64_64_64,64,64,64,false)
GEMM_Q4(gemm_q4_128_64_16,128,64,16,false)
GEMM_Q4(gemm_q4_64_128_16,64,128,16,false)
GEMM_Q4(gemm_q4_64_64_16_ping,64,64,16,true)

kernel void gemm_gate_bf16(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]],
 device ushort* y [[buffer(2)]],device ushort* trace [[buffer(3)]],device const ushort* table [[buffer(4)]],
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 threadgroup ushort4 av[64*16/4],bv[64*16/4];
 gemm<64,64,8,ushort,ushort,false,4,true,false,8,ushort,ushort,float,1,ushort,false,false,false,false,false,0,false,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv),nullptr,nullptr,trace,table);
}
kernel void gemm_gate_half(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],
 device ushort* y [[buffer(2)]],device ushort* trace [[buffer(3)]],device const ushort* table [[buffer(4)]],
 device const float* sa [[buffer(5)]],device const float* sb [[buffer(6)]],
 constant Shape& s [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 threadgroup half4 av[64*16/4],bv[64*16/4];
 gemm<64,64,8,half,ushort,false,4,true,false,8,half,half,half,1,half,true,false,false,false,false,0,false,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb,trace,table);
}

kernel void gemm_gate_bf16_compact(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]],
 device ushort* y [[buffer(2)]],device ushort* unused_trace [[buffer(3)]],device const ushort* table [[buffer(4)]],
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 threadgroup ushort4 av[64*16/4],bv[64*16/4];
 gemm<64,64,8,ushort,ushort,false,4,true,false,8,ushort,ushort,float,1,ushort,false,false,false,false,false,0,false,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv),nullptr,nullptr,nullptr,table);
}
kernel void gemm_gate_half_compact(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],
 device ushort* y [[buffer(2)]],device ushort* unused_trace [[buffer(3)]],device const ushort* table [[buffer(4)]],
 device const float* sa [[buffer(5)]],device const float* sb [[buffer(6)]],
 constant Shape& s [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 threadgroup half4 av[64*16/4],bv[64*16/4];
 gemm<64,64,8,half,ushort,false,4,true,false,8,half,half,half,1,half,true,false,false,false,false,0,false,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb,nullptr,table);
}

GEMM_PREPARED(gemm_prepared_half16,16)
GEMM_PREPARED(gemm_prepared_half32,32)

GEMM_VARIANT(gemm_64_64_16_s4,64,64,16,4,false)
GEMM_VARIANT(gemm_64_64_16_s8,64,64,16,8,false)
GEMM_VARIANT(gemm_64_64_16_snake,64,64,16,1,true)
GEMM_VARIANT(gemm_64_64_16_s4_snake,64,64,16,4,true)
GEMM_VARIANT(gemm_64_128_16_s4,64,128,16,4,true)
GEMM_VARIANT(gemm_128_64_16_s4,128,64,16,4,true)
GEMM_VARIANT_LAYOUT(gemm_64_64_16_contig,64,64,16,1,false,true)
GEMM_VARIANT_LAYOUT(gemm_64_64_16_contig_s4,64,64,16,4,true,true)
GEMM_VARIANT(gemm_32_64_16_s4,32,64,16,4,true)
#define GEMM_PING(NAME,BM,BN,BK,PAD) \
kernel void NAME(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],constant Shape& s [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup ushort4 av[2*BM*(BK+PAD)/4],bv[2*BN*(BK+PAD)/4]; \
 gemm<BM,BN,BK,ushort,ushort,false,4,true,false,PAD,ushort,ushort,float,1,ushort,false,false,false,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv)); \
}
GEMM_PING(gemm_ping_64_64_8,64,64,8,8)
GEMM_PING(gemm_ping_64_64_16,64,64,16,8)
GEMM_PING(gemm_ping_64_64_32,64,64,32,8)
GEMM_PING(gemm_ping_64_64_8_pad4,64,64,8,4)
GEMM_PING(gemm_ping_64_128_8,64,128,8,8)
GEMM_PING(gemm_ping_128_64_8,128,64,8,8)
// Direct device-to-fragment load experiments. Retain the exact K order.
#define GEMM_DIRECT(NAME,BM,BN,BK,DIRECT,PING) \
kernel void NAME(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],constant Shape& s [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup ushort4 av[(DIRECT&1)?1:(PING?2:1)*BM*(BK+8)/4],bv[(DIRECT&2)?1:(PING?2:1)*BN*(BK+8)/4]; \
 gemm<BM,BN,BK,ushort,ushort,false,4,true,false,8,ushort,ushort,float,1,ushort,false,false,false,PING,false,DIRECT>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv)); \
}
GEMM_DIRECT(gemm_direct_a8,64,64,8,1,false)
GEMM_DIRECT(gemm_direct_b8,64,64,8,2,false)
GEMM_DIRECT(gemm_direct_ab8,64,64,8,3,false)
GEMM_DIRECT(gemm_direct_ab16,64,64,16,3,false)
GEMM_DIRECT(gemm_direct_a16_ping,64,64,16,1,true)
GEMM_DIRECT(gemm_direct_b16_ping,64,64,16,2,true)
GEMM_DIRECT(gemm_direct_ab8_wide,64,128,8,3,false)
GEMM_DIRECT(gemm_direct_ab8_tall,128,64,8,3,false)
#define GEMM_WIDELOAD(NAME,BK,PING) \
kernel void NAME(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],constant Shape& s [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[(PING?2:1)*64*(BK+8)/8],bv[(PING?2:1)*64*(BK+8)/8]; \
 gemm<64,64,BK,ushort,ushort,false,4,true,false,8,ushort,ushort,float,1,ushort,false,false,false,PING,false,0,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv)); \
}
GEMM_WIDELOAD(gemm_direct_wideload8,8,false)
GEMM_WIDELOAD(gemm_direct_wideload16,16,false)
GEMM_WIDELOAD(gemm_direct_wideload8_ping,8,true)
// Destination is [output-row tile, K tile, row, column]; adjacent
// workgroup lanes now read consecutive bytes of the same K tile.
kernel void pack_weight_tile(device const ushort4* x [[buffer(0)]],device ushort4* y [[buffer(1)]],
 constant Shape& s [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    // s.m=BN, s.n=rows, s.k=columns. BK is fixed at 8.
    if(i>=s.n*s.k/4)return;
    uint tile=i/(s.m*2), within=i%(s.m*2),row=(tile/(s.k/8))*s.m+within/2;
    uint col=(tile%(s.k/8))*2+within%2;
    y[i]=x[row*(s.k/4)+col];
}
#define GEMM_PACKED(NAME,BM,BN,PING) \
kernel void NAME(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],constant Shape& s [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup ushort4 av[(PING?2:1)*BM*16/4],bv[(PING?2:1)*BN*16/4]; \
 gemm<BM,BN,8,ushort,ushort,false,4,true,false,8,ushort,ushort,float,1,ushort,false,false,false,PING,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv)); \
}
GEMM_PACKED(gemm_packed_64_64,64,64,false)
GEMM_PACKED(gemm_packed_64_128,64,128,true)
GEMM_PACKED(gemm_packed_128_64,128,64,true)
// Exact FP32 accumulation, different shared-memory stride and representation.
#define GEMM_STAGE(NAME,BK,PAD,SA,SB,VA,VB) \
kernel void NAME(device const ushort* x [[buffer(0)]], \
 device const ushort* w [[buffer(1)]],device ushort* y [[buffer(2)]], \
 constant Shape& s [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]], \
 uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup VA av[64*(BK+PAD)/4];threadgroup VB bv[64*(BK+PAD)/4]; \
 gemm<64,64,BK,ushort,ushort,false,4,true,false,PAD,SA,SB>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup SA*>(av),reinterpret_cast<threadgroup SB*>(bv)); \
}
GEMM_STAGE(gemm_64_64_8_pad4,8,4,ushort,ushort,ushort4,ushort4)
GEMM_STAGE(gemm_64_64_8_pad16,8,16,ushort,ushort,ushort4,ushort4)
GEMM_STAGE(gemm_64_64_8_pad32,8,32,ushort,ushort,ushort4,ushort4)
GEMM_STAGE(gemm_64_64_8_float_a,8,4,float,ushort,float4,ushort4)
GEMM_STAGE(gemm_64_64_8_float_b,8,4,ushort,float,ushort4,float4)
GEMM_STAGE(gemm_64_64_8_float_ab,8,4,float,float,float4,float4)
GEMM_STAGE(gemm_64_64_16_float_ab,16,4,float,float,float4,float4)
// Experimental: scale BF16 into FP16 operand range, accumulate in FP32,
 // undo the power-of-two scaling before BF16 rounding.
#define GEMM_HALF(NAME,BM,BN,BK,SCALE) \
kernel void NAME(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],constant Shape& s [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half4 av[BM*(BK+8)/4],bv[BN*(BK+8)/4]; \
 gemm<BM,BN,BK,ushort,ushort,false,4,true,false,8,half,half,half,SCALE>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv)); \
}
GEMM_HALF(gemm_half_64_64_8_s16,64,64,8,16)
GEMM_HALF(gemm_half_64_64_16_s16,64,64,16,16)
GEMM_HALF(gemm_half_64_64_32_s16,64,64,32,16)
GEMM_HALF(gemm_half_64_64_16_s64,64,64,16,64)
GEMM_HALF(gemm_half_64_128_16_s16,64,128,16,16)
kernel void half_scale64(device const ushort* x [[buffer(0)]],device float* inverse [[buffer(1)]],
 constant Shape& s [[buffer(2)]],uint group [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
    uint first=group*64*s.k/4,count=min(64U,s.m-group*64)*s.k/4;
    device const ushort4* src=reinterpret_cast<device const ushort4*>(x)+first;
    ushort4 mx4=ushort4(0);
    for(uint i=tid;i<count;i+=256) mx4=max(mx4,src[i]&ushort4(0x7fff));
    uint mx=simd_max(uint(max(max(mx4.x,mx4.y),max(mx4.z,mx4.w))));
    threadgroup uint maxima[8];
    if(lane==0)maxima[sg]=mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){
        uint m=0;for(uint i=0;i<8;i++)m=max(m,maxima[i]);
        int exponent=int(m>>7)-127;
        int shift=m==0?0:clamp(14-exponent,-32,32);
        inverse[group]=as_type<float>(uint(127-shift)<<23);
    }
}
#define GEMM_INLINE_HALF(NAME,BK) \
kernel void NAME(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half4 av[64*(BK+8)/4],bv[64*(BK+8)/4]; \
 gemm<64,64,BK,ushort,ushort,false,4,true,false,8,half,half,half,1,ushort,true,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_INLINE_HALF(gemm_inline_half8,8)
GEMM_INLINE_HALF(gemm_inline_half16,16)
GEMM_INLINE_HALF(gemm_inline_half32,32)
#define GEMM_GROUPS(NAME,BM,BN,BK,GM,GN) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half4 av[BM*(BK+8)/4],bv[BN*(BK+8)/4]; \
 gemm<BM,BN,BK,half,ushort,false,4,true,false,8,half,half,half,1,half,true,false,false,false,false,0,false,false,false,false,GM,GN>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_GROUPS(gemm_groups_32_64_1_2_8,32,64,8,1,2)
GEMM_GROUPS(gemm_groups_64_32_2_1_8,64,32,8,2,1)
GEMM_GROUPS(gemm_groups_64_64_1_4_8,64,64,8,1,4)
GEMM_GROUPS(gemm_groups_64_64_4_1_8,64,64,8,4,1)
GEMM_GROUPS(gemm_groups_64_64_2_4_8,64,64,8,2,4)
GEMM_GROUPS(gemm_groups_64_64_4_2_8,64,64,8,4,2)
GEMM_GROUPS(gemm_groups_64_128_2_4_8,64,128,8,2,4)
GEMM_GROUPS(gemm_groups_128_64_4_2_8,128,64,8,4,2)
GEMM_GROUPS(gemm_groups_64_64_2_4_16,64,64,16,2,4)
GEMM_GROUPS(gemm_groups_64_64_4_2_16,64,64,16,4,2)
#define GEMM_HALF_SHAPE(NAME,BM,BN,BK,STRIPE,PING,DIRECT) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half4 av[(DIRECT&1)?1:(PING?2:1)*BM*(BK+8)/4],bv[(DIRECT&2)?1:(PING?2:1)*BN*(BK+8)/4]; \
 gemm<BM,BN,BK,half,ushort,false,STRIPE,true,false,8,half,half,half,1,half,true,false,false,PING,false,DIRECT>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_HALF_SHAPE(gemm_half_shape_128_64,128,64,8,4,false,0)
GEMM_HALF_SHAPE(gemm_half_shape_64_128,64,128,8,4,false,0)
GEMM_HALF_SHAPE(gemm_half_shape_32_64,32,64,16,4,false,0)
GEMM_HALF_SHAPE(gemm_half_shape_64_32,64,32,16,4,false,0)
GEMM_HALF_SHAPE(gemm_half_shape_128_32,128,32,8,4,false,0)
GEMM_HALF_SHAPE(gemm_half_shape_32_128,32,128,8,4,false,0)
GEMM_HALF_SHAPE(gemm_half_shape_64_64_ping,64,64,8,4,true,0)
GEMM_HALF_SHAPE(gemm_half_shape_128_64_ping,128,64,8,4,true,0)
GEMM_HALF_SHAPE(gemm_half_shape_64_128_ping,64,128,8,4,true,0)
GEMM_HALF_SHAPE(gemm_half_shape_64_64_direct,64,64,8,4,false,3)
#define GEMM_HALF_WIDELOAD(NAME,BK,PING) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[(PING?2:1)*64*(BK+8)/8],bv[(PING?2:1)*64*(BK+8)/8]; \
 gemm<64,64,BK,half,ushort,false,4,true,false,8,half,half,half,1,half,true,false,false,PING,false,0,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_HALF_WIDELOAD(gemm_half_shape_wideload8,8,false)
GEMM_HALF_WIDELOAD(gemm_half_shape_wideload16,16,false)
GEMM_HALF_WIDELOAD(gemm_half_shape_wideload8_ping,8,true)
// Diagnostic layout: [64-row tile, reduction tile, row, eight half values].
// Unlike row-major storage, the workgroup's 128-bit operand reads are adjacent.
// Pad the final row tile explicitly; preserve the original per-64-row scales.
kernel void pack_half_tile64(device const uint4* x [[buffer(0)]],device uint4* y [[buffer(1)]],
 constant Shape& s [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint groups=(s.m+63)/64, bk=s.n/8, k=s.k/8;
    if(i>=groups*64*k)return;
    uint row=(i/(64*k))*64+(i/bk)%64;
    uint col=((i%(64*k))/(64*bk))*bk+i%bk;
    y[i]=row<s.m?x[row*k+col]:uint4(0);
}
GEMM_HALF_TILE(gemm_half_tile_w8,8,false)
GEMM_HALF_TILE(gemm_half_tile_both16,16,true)
GEMM_HALF_TILE(gemm_half_tile_both32,32,true)
#define GEMM_NATIVE_LOAD(NAME,BK) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half4 av[64*(BK+8)/4],bv[64*(BK+8)/4]; \
 gemm<64,64,BK,half,ushort,false,4,true,true,8,half,half,half,1,half,true,false,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_NATIVE_LOAD(gemm_load_half8,8)
GEMM_NATIVE_LOAD(gemm_load_half16,16)
GEMM_NATIVE_LOAD(gemm_load_half32,32)
#endif
