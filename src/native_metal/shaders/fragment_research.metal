#ifdef NATIVE_GEMM_TUNING
kernel void gemm_fragment_packed(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half a[1],b[1];
    gemm<64,64,8,half,ushort,false,4,true,false,0,half,half,half,1,half,true,false,false,false,true,3,true,false,false,false,2,2,true,true,0,0,true>(x,w,y,nullptr,s,group,tid,sg,lane,a,b,sa,sb);
}
// Model-specific 64x64 tile: two SIMD groups, each owning four
// interleaved row fragments and eight column fragments. Packed operands
// are already in lane order, so no threadgroup scratch or barrier is
// necessary. Keep the K8 and snake traversal of the qualified kernel.
kernel void gemm_fragment_wide_n_specialized(
    device const uint4* activation [[buffer(0)]],
    device const uint4* weight [[buffer(1)]],
    device ushort* output [[buffer(2)]],
    device const float* activation_scale [[buffer(3)]],
    device const float* weight_scale [[buffer(4)]],
    constant Shape& s [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint ROW_FRAGMENTS = 4, COL_FRAGMENTS = 8;
    constexpr uint TILE = 64, K_TILE = 8, STRIPE = 4;
    const uint gx = (s.n + TILE - 1) / TILE;
    const uint gy = (s.m + TILE - 1) / TILE;
    const uint stripe = group.y / STRIPE * STRIPE;
    const uint height = min(STRIPE, gy - stripe);
    const uint index = (group.y - stripe) * gx + group.x;
    group = uint2(index / height, stripe + index % height);
    const uint lane_row = (lane / 4 & 4) + (lane / 2 % 4);
    const uint lane_col = (lane / 4 & 2) * 2 + (lane % 2) * 2;
    const uint k_tiles = s.k / K_TILE;
    const uint a_base = group.y * k_tiles * TILE + sg * 32 + lane;
    const uint b_base = group.x * k_tiles * TILE + lane;

    simdgroup_matrix<float, 8, 8> acc[ROW_FRAGMENTS][COL_FRAGMENTS];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROW_FRAGMENTS; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < COL_FRAGMENTS; ++j) {
            acc[i][j].thread_elements()[0] = 0.0f;
            acc[i][j].thread_elements()[1] = 0.0f;
        }
    }
    for (uint kt = 0; kt < k_tiles; ++kt) {
        const uint4 av = activation[a_base + kt * TILE];
        const uint4 bv0 = weight[b_base + kt * TILE];
        const uint4 bv1 = weight[b_base + kt * TILE + 32];
        simdgroup_matrix<half, 8, 8> a[ROW_FRAGMENTS], b[COL_FRAGMENTS];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < ROW_FRAGMENTS; ++i) {
            const half2 z = as_type<half2>(av[i]);
            a[i].thread_elements()[0] = z.x;
            a[i].thread_elements()[1] = z.y;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < COL_FRAGMENTS; ++j) {
            const half2 z = as_type<half2>((j & 1) ? bv1[j / 2] : bv0[j / 2]);
            b[j].thread_elements()[0] = z.x;
            b[j].thread_elements()[1] = z.y;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < ROW_FRAGMENTS; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < COL_FRAGMENTS; ++j) {
                const uint col = (i & 1) ? COL_FRAGMENTS - 1 - j : j;
                simdgroup_multiply_accumulate(acc[i][col], a[i], b[col], acc[i][col]);
            }
        }
    }
    // All fragments in this physical tile share the two scale factors.
    const float correction = activation_scale[group.y] * weight_scale[group.x];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROW_FRAGMENTS; ++i) {
        const uint r = group.y * TILE + sg * 8 + lane_row + i * 16;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < COL_FRAGMENTS; ++j) {
            const uint c = group.x * TILE + lane_col + j * 8;
            if (r < s.m && c < s.n)
                output[r * s.n + c] = to_bf(acc[i][j].thread_elements()[0] * correction);
            if (r < s.m && c + 1 < s.n)
                output[r * s.n + c + 1] = to_bf(acc[i][j].thread_elements()[1] * correction);
        }
    }
}

kernel void gemm_fragment_gate_split_m(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const ushort* table [[buffer(3)]],device const float* sa [[buffer(4)]],device const float* sb [[buffer(5)]],constant Shape& s [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){fragment_gate<2>(x,w,y,table,sa,sb,s,group,sg,lane);}
// Gate and value use independent SIMD groups. A single shared BF16
// tile exchanges the rounded gate values; all dots retain K8 order.
template<uint ColGroups>
inline void fragment_gate_exchange(device const half* x,device const half* w,
    device ushort* y,device const ushort* table,device const float* sa,
    device const float* sb,constant Shape& s,uint2 group,uint sg,uint lane,
    threadgroup ushort* shared_gate) {
    uint gx=(s.n+63)/64,gy=(s.m+63)/64;
    uint stripe=group.y/4*4,height=min(4u,gy-stripe),index=(group.y-stripe)*gx+group.x;
    group=uint2(index/height,stripe+index%height);
    constexpr uint NC=8/ColGroups;
    uint owner=sg%(2*ColGroups),row_owner=owner/ColGroups,col_owner=owner%ColGroups;
    bool value=sg>=2*ColGroups;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=row_owner*8+fm,c0=col_owner*8+fn;
    simdgroup_matrix<float,8,8> acc[4][NC];
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++){
            acc[i][j].thread_elements()[0]=0.0f;
            acc[i][j].thread_elements()[1]=0.0f;
        }
    }
    uint tiles=s.k/8,weight_tile=group.x+(value?s.n/64:0);
    for(uint k=0;k<tiles;k++){
        uint4 ap=reinterpret_cast<device const uint4*>(x)[(group.y*tiles+k)*64+row_owner*32+lane];
        uint off=(weight_tile*tiles+k)*64+lane;
        uint4 b0=reinterpret_cast<device const uint4*>(w)[off+col_owner*32];
        uint4 b1=ColGroups==1?reinterpret_cast<device const uint4*>(w)[off+32]:b0;
        simdgroup_matrix<half,8,8> a[4],b[NC];
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){
            half2 t=as_type<half2>(ap[i]);
            a[i].thread_elements()[0]=t.x;a[i].thread_elements()[1]=t.y;
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<NC;j++){
            half2 t=as_type<half2>(ColGroups==1?((j&1)?b1[j/2]:b0[j/2]):b0[j]);
            b[j].thread_elements()[0]=t.x;b[j].thread_elements()[1]=t.y;
        }
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                uint col=i&1?NC-1-j:j;
                simdgroup_multiply_accumulate(acc[i][col],a[i],b[col],acc[i][col]);
            }
        }
    }
    float correction=sa[group.y]*sb[weight_tile];
    if(!value){
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                uint r=r0+i*16,c=c0+j*(ColGroups==1?8:16);
                ushort g0=to_bf(acc[i][j].thread_elements()[0]*correction);
                ushort g1=to_bf(acc[i][j].thread_elements()[1]*correction);
                shared_gate[r*64+c]=table[g0];
                shared_gate[r*64+c+1]=table[g1];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(value){
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<NC;j++){
                uint r=r0+i*16,c=c0+j*(ColGroups==1?8:16);
                uint row=group.y*64+r,col=group.x*64+c;
                if(row<s.m && col<s.n){
                    #pragma clang loop unroll(full)
                    for(uint t=0;t<2;t++){
                        ushort v=to_bf(acc[i][j].thread_elements()[t]*correction);
                        y[row*s.n+col+t]=as_type<ushort>(bfloat(as_type<bfloat>(shared_gate[r*64+c+t])*as_type<bfloat>(v)));
                    }
                }
            }
        }
    }
}
#define GATE_EXCHANGE(NAME,COLS) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const ushort* table [[buffer(3)]],device const float* sa [[buffer(4)]],device const float* sb [[buffer(5)]],constant Shape& s [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup ushort gate[4096]; \
 fragment_gate_exchange<COLS>(x,w,y,table,sa,sb,s,group,sg,lane,gate); \
}
GATE_EXCHANGE(gemm_gate_exchange4,1)
GATE_EXCHANGE(gemm_gate_exchange8,2)
#undef GATE_EXCHANGE

#define FRAGMENT_REUSE(NAME,GM,GN,PAIR,WALK) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half a[1],b[1]; \
 gemm<64,64,8,half,ushort,false,4,true,false,0,half,half,half,1,half,true,false,false,false,true,3,true,false,false,false,GM,GN,true,true,PAIR,0,true,WALK>(x,w,y,nullptr,s,group,tid,sg,lane,a,b,sa,sb); \
}
FRAGMENT_REUSE(gemm_fragment_packed_wide_m,1,2,0,false)
FRAGMENT_REUSE(gemm_fragment_packed_walk,2,2,0,true)
FRAGMENT_REUSE(gemm_fragment_packed_pair,2,2,4,true)
FRAGMENT_REUSE(gemm_fragment_packed_wide_n_pair,2,1,4,false)
FRAGMENT_REUSE(gemm_fragment_packed_wide_n_walk,2,1,4,true)
// Independent wide-N register pipeline, no change to reduction order.
kernel void gemm_fragment_packed_wide_n_prefetch(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half a[1],b[1];
    gemm<64,64,8,half,ushort,false,4,true,false,0,half,half,half,1,half,true,false,false,false,true,3,true,false,false,false,2,1,true,true,4,0,true,true,true>(x,w,y,nullptr,s,group,tid,sg,lane,a,b,sa,sb);
}

// Keep the physical fragment packing and K8 accumulation; change only
// output workgroup traversal to test cache reuse in the production layout.
#define FRAGMENT_STRIPE(NAME,STRIPE) \
 kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
 threadgroup half a[1],b[1]; \
 gemm<64,64,8,half,ushort,false,STRIPE,true,false,0,half,half,half,1,half,true,false,false,false,true,3,true,false,false,false,2,2,true,true,0,0,true>(x,w,y,nullptr,s,group,tid,sg,lane,a,b,sa,sb); \
 }
FRAGMENT_STRIPE(gemm_fragment_packed_stripe1,1)
FRAGMENT_STRIPE(gemm_fragment_packed_stripe8,8)
FRAGMENT_STRIPE(gemm_fragment_packed_stripe16,16)
#undef FRAGMENT_STRIPE
#endif

