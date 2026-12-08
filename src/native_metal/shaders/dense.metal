// Bias is added to the FP32 accumulator before the output conversion.
#define DENSE_VARIANT(NAME,X,Y,BK,STRIPE,SNAKE) \
kernel void NAME(device const X* x [[buffer(0)]],device const ushort* w [[buffer(1)]], \
 device const ushort* bias [[buffer(2)]],device Y* y [[buffer(3)]], \
 constant Shape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]], \
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]], \
 uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup vec<X,4> av[64*(BK+8)/4];threadgroup ushort4 bv[64*(BK+8)/4]; \
 gemm<64,64,BK,X,Y,true,STRIPE,SNAKE>(x,w,y,bias,s,group,tid,sg,lane,reinterpret_cast<threadgroup X*>(av),reinterpret_cast<threadgroup ushort*>(bv)); \
}
#define DENSE(NAME,X,Y,BK) DENSE_VARIANT(NAME,X,Y,BK,1,false)
DENSE(dense_bf16_bias,ushort,ushort,16)
#ifdef NATIVE_GEMM_TUNING
DENSE_VARIANT(dense_bf16_bias_s4,ushort,ushort,8,4,true)
#endif
DENSE(dense_f32_bias,float,float,16)
DENSE(dense_f32_short,float,float,8)
