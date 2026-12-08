// Convert each 64-row group once. Power-of-two scaling keeps the largest
// finite BF16 value in FP16 normal range; tiny values may round to zero.
// No model weights are modified on disk.
template<bool Tile,bool Fragment=false>
inline void half_pack64_impl(device const ushort* x,device half* y,device float* inverse,constant Shape& s,uint group,uint tid,uint lane,uint sg,threadgroup uint* maxima,threadgroup float& factor) {
    uint first=group*64*s.k/4, count=min(64U,s.m-group*64)*s.k/4;
    device const ushort4* src=reinterpret_cast<device const ushort4*>(x)+first;
    device half4* dst=reinterpret_cast<device half4*>(y)+first;
    ushort4 mx4=ushort4(0);
    for(uint i=tid;i<count;i+=256) mx4=max(mx4,src[i]&ushort4(0x7fff));
    uint mx=simd_max(uint(max(max(mx4.x,mx4.y),max(mx4.z,mx4.w))));
    if(lane==0)maxima[sg]=mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){
        uint m=0;for(uint i=0;i<8;i++)m=max(m,maxima[i]);
        int exponent=int(m>>7)-127;
        int shift=m==0?0:clamp(14-exponent,-32,32);
        factor=as_type<float>(uint(shift+127)<<23);
        inverse[group]=as_type<float>(uint(127-shift)<<23);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr(Fragment){
        uint count_rows=min(64U,s.m-group*64);
        for(uint id=tid;id<(s.k/8)*64;id+=256){
            uint lane=id%32,side=(id/32)%2,k8=id/64;
            uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
            uint4 out;
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                uint r=side*8+fm+i*16;
                ushort2 z=r<count_rows?*reinterpret_cast<device const ushort2*>(x+(group*64+r)*s.k+k8*8+fn):ushort2(0);
                out[i]=as_type<uint>(half2(as_type<float2>(uint2(z)<<16)*factor));
            }
            reinterpret_cast<device uint4*>(y)[group*(s.k/8)*64+id]=out;
        }
        return;
    }
    for(uint i=tid;i<count;i+=256){
        uint row=i/(s.k/4),col=i%(s.k/4);
        uint dest=Tile?((col/2)*64+row)*2+col%2:i;
        dst[dest]=half4(as_type<float4>(uint4(src[i])<<16)*factor);
    }
}

kernel void half_pack64(device const ushort* x [[buffer(0)]],device half* y [[buffer(1)]],
 device float* inverse [[buffer(2)]],constant Shape& s [[buffer(3)]],
 uint group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint maxima[8];threadgroup float factor;
    half_pack64_impl<false>(x,y,inverse,s,group,tid,lane,sg,maxima,factor);
}
kernel void half_pack64_tiled8(device const ushort* x [[buffer(0)]],device half* y [[buffer(1)]],
 device float* inverse [[buffer(2)]],constant Shape& s [[buffer(3)]],
 uint group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint maxima[8];threadgroup float factor;
    half_pack64_impl<true>(x,y,inverse,s,group,tid,lane,sg,maxima,factor);
}
#define GEMM_PREPARED(NAME,BK) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half4 av[64*(BK+8)/4],bv[64*(BK+8)/4]; \
 gemm<64,64,BK,half,ushort,false,4,true,false,8,half,half,half,1,half,true>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_PREPARED(gemm_prepared_half8,8)

#define GEMM_HALF_TILE(NAME,BK,PA) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]], \
 constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[64*(BK+8)/8],bv[64*(BK+8)/8]; \
 gemm<64,64,BK,half,ushort,false,4,true,false,8,half,half,half,1,half,true,false,false,false,true,0,true,false,false,false,2,2,PA>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
GEMM_HALF_TILE(gemm_half_tile_both8,8,true)

kernel void half_pack64_fragments(device const ushort* x [[buffer(0)]],device half* y [[buffer(1)]],device float* inverse [[buffer(2)]],constant Shape& s [[buffer(3)]],uint group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint maxima[8];threadgroup float factor;
    half_pack64_impl<true,true>(x,y,inverse,s,group,tid,lane,sg,maxima,factor);
}
// Two SIMD groups own 32x64 output fragments within the same 64x64
// physical tile. Keep the K8 accumulation and all BF16 rounding exact.
kernel void gemm_fragment_packed_wide_n(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half a[1],b[1];
    gemm<64,64,8,half,ushort,false,4,true,false,0,half,half,half,1,half,true,false,false,false,true,3,true,false,false,false,2,1,true,true,0,0,true>(x,w,y,nullptr,s,group,tid,sg,lane,a,b,sa,sb);
}

