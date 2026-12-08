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

// FC1 gate and value are separate 64-column fragment tiles. Reuse A
// in registers, preserve each dot product's original K8 order and the
// BF16 boundaries of the standalone projection and SwiGLU kernels.
template<uint RowSplit>
inline void fragment_gate(device const half* x,device const half* w,device ushort* y,device const ushort* table,device const float* sa,device const float* sb,constant Shape& s,uint2 group,uint sg,uint lane){
    uint gx=(s.n+63)/64,gy=(s.m+63)/64;
    uint stripe=group.y/4*4,height=min(4u,gy-stripe),index=(group.y-stripe)*gx+group.x;
    group=uint2(index/height,stripe+index%height);
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    constexpr uint TM=4/RowSplit;
    uint row_owner=RowSplit==1?sg/2:(sg/2)%2,part=RowSplit==1?0:sg/4;
    uint r0=group.y*64+row_owner*8+part*TM*16+fm,c0=group.x*64+(sg%2)*8+fn;
    simdgroup_matrix<float,8,8> g[TM][4],v[TM][4];
    #pragma clang loop unroll(full)
    for(uint i=0;i<TM;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            g[i][j].thread_elements()[0]=0.0f;g[i][j].thread_elements()[1]=0.0f;
            v[i][j].thread_elements()[0]=0.0f;v[i][j].thread_elements()[1]=0.0f;
        }
    }
    uint tiles=s.k/8;
    for(uint k=0;k<tiles;k++){
        uint4 ap=reinterpret_cast<device const uint4*>(x)[(group.y*tiles+k)*64+row_owner*32+lane];
        uint off=(group.x*tiles+k)*64+(sg%2)*32+lane;
        uint4 gp=reinterpret_cast<device const uint4*>(w)[off];
        uint4 vp=reinterpret_cast<device const uint4*>(w)[off+(s.n/64)*tiles*64];
        simdgroup_matrix<half,8,8> a[TM],b[4],c[4];
        #pragma clang loop unroll(full)
        for(uint i=0;i<TM;i++){
            half2 t=as_type<half2>(ap[part*TM+i]);a[i].thread_elements()[0]=t.x;a[i].thread_elements()[1]=t.y;
        }
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){
            half2 t=as_type<half2>(gp[i]);b[i].thread_elements()[0]=t.x;b[i].thread_elements()[1]=t.y;
            t=as_type<half2>(vp[i]);c[i].thread_elements()[0]=t.x;c[i].thread_elements()[1]=t.y;
        }
        #pragma clang loop unroll(full)
        for(uint i=0;i<TM;i++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                uint col=i&1?3-j:j;
                simdgroup_multiply_accumulate(g[i][col],a[i],b[col],g[i][col]);
                simdgroup_multiply_accumulate(v[i][col],a[i],c[col],v[i][col]);
            }
        }
    }
    float gs=sa[group.y]*sb[group.x],vs=sa[group.y]*sb[group.x+s.n/64];
    #pragma clang loop unroll(full)
    for(uint i=0;i<TM;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+i*16,c=c0+j*16;
            if(r<s.m && c<s.n){
                #pragma clang loop unroll(full)
                for(uint t=0;t<2;t++){
                    ushort gate=to_bf(g[i][j].thread_elements()[t]*gs);
                    ushort val=to_bf(v[i][j].thread_elements()[t]*vs);
                    y[r*s.n+c+t]=as_type<ushort>(bfloat(as_type<bfloat>(table[gate])*as_type<bfloat>(val)));
                }
            }
        }
    }
}
kernel void gemm_fragment_gate(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const ushort* table [[buffer(3)]],device const float* sa [[buffer(4)]],device const float* sb [[buffer(5)]],constant Shape& s [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){fragment_gate<1>(x,w,y,table,sa,sb,s,group,sg,lane);}
kernel void gemm_fragment_gate_split_m(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const ushort* table [[buffer(3)]],device const float* sa [[buffer(4)]],device const float* sb [[buffer(5)]],constant Shape& s [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){fragment_gate<2>(x,w,y,table,sa,sb,s,group,sg,lane);}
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

