#define DENSE_HALF_IMPL(NAME,BK,TILE) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]], \
 device const ushort* bias [[buffer(2)]],device ushort* y [[buffer(3)]],device const float* sa [[buffer(4)]],device const float* sb [[buffer(5)]], \
 constant Shape& s [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup uint4 av[64*(BK+8)/8],bv[64*(BK+8)/8]; \
 gemm<64,64,BK,half,ushort,true,4,true,false,8,half,half,half,1,half,true,false,false,false,TILE,0,TILE,false,false,false,2,2,TILE>(x,w,y,bias,s,group,tid,sg,lane,reinterpret_cast<threadgroup half*>(av),reinterpret_cast<threadgroup half*>(bv),sa,sb); \
}
DENSE_HALF_IMPL(dense_prepared_half8,8,false)
DENSE_HALF_IMPL(dense_prepared_half32,32,false)
DENSE_HALF_IMPL(dense_prepared_tiled8,8,true)


