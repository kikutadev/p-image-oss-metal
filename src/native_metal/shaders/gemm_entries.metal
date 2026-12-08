#define GEMM_VARIANT_LAYOUT(NAME,BM,BN,BK,STRIPE,SNAKE,CONTIG) \
kernel void NAME(device const ushort* x [[buffer(0)]], \
 device const ushort* w [[buffer(1)]],device ushort* y [[buffer(2)]], \
 constant Shape& s [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]], \
 uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup ushort4 av[BM*(BK+8)/4], bv[BN*(BK+8)/4]; \
 gemm<BM,BN,BK,ushort,ushort,false,STRIPE,SNAKE,CONTIG>(x,w,y,nullptr,s,group,tid,sg,lane,reinterpret_cast<threadgroup ushort*>(av),reinterpret_cast<threadgroup ushort*>(bv)); \
}
#define GEMM_VARIANT(NAME,BM,BN,BK,STRIPE,SNAKE) GEMM_VARIANT_LAYOUT(NAME,BM,BN,BK,STRIPE,SNAKE,false)
#define GEMM(NAME,BM,BN,BK) GEMM_VARIANT(NAME,BM,BN,BK,1,false)
GEMM(gemm_64_64_16,64,64,16)
GEMM(gemm_64_64_32,64,64,32)
GEMM(gemm_64_32_32,64,32,32)
GEMM(gemm_32_64_32,32,64,32)
GEMM_VARIANT(gemm_64_64_8_s4,64,64,8,4,true)
