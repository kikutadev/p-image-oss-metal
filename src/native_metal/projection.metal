// Model-specific G64 affine expansion and dense BF16 GEMM.
// SIMD fragment lane mapping follows Apple MLX (Copyright 2024 Apple Inc.,
// MIT; see third-party/MLX-LICENSE). No MLX code is linked or called.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf(ushort x) { return as_type<float>(uint(x) << 16); }
inline ushort to_bf(float x) {
    uint u=as_type<uint>(x);
    if ((u & 0x7fffffffU)>0x7f800000U) return ushort((u>>16)|0x40U);
    return ushort((u+0x7fffU+((u>>16)&1U))>>16);
}
struct Shape { uint m,n,k; };

kernel void expand_g64(device const uint* packed [[buffer(0)]],
    device const ushort* scale [[buffer(1)]],
    device const ushort* bias [[buffer(2)]],
    device ushort* out [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if(i>=s.n*(s.k/8)) return;
    uint row=i/(s.k/8), col=(i%(s.k/8))*8;
    uint group=row*(s.k/64)+col/64;
    float a=bf(scale[group]), b=bf(bias[group]);
    uint w=packed[i];
    for(uint j=0;j<8;j++) out[i*8+j]=to_bf(fma(float((w>>(j*4))&15U),a,b));
}

#ifdef NATIVE_GEMM_TUNING
// Preserve scalar FMA and ties-to-even BF16 rounding, but issue aligned
// vector stores. G64 means every packed uint begins at an 8-word boundary.
inline ushort4 bf4(float4 x){
    uint4 u=as_type<uint4>(x);
    uint4 rounded=(u+0x7fffU+((u>>16)&1U))>>16;
    return ushort4(select(rounded,(u>>16)|0x40U,(u&0x7fffffffU)>0x7f800000U));
}
kernel void expand_g64_vector(device const uint* packed [[buffer(0)]],
    device const ushort* scale [[buffer(1)]],device const ushort* bias [[buffer(2)]],
    device ushort4* out [[buffer(3)]],constant Shape& s [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if(i>=s.n*(s.k/8)) return;
    uint g=i/8,w=packed[i];
    float4 a=bf(scale[g]),b=bf(bias[g]);
    out[2*i]=bf4(fma(float4((uint4(w)>>uint4(0,4,8,12))&15U),a,b));
    out[2*i+1]=bf4(fma(float4((uint4(w)>>uint4(16,20,24,28))&15U),a,b));
}
#endif

inline float input_float(ushort x){return bf(x);}
inline float input_float(float x){return x;}
inline half input_float(half x){return x;}
inline void store_gemm(device ushort* y,uint i,float x){y[i]=to_bf(x);}
inline void store_gemm(device float* y,uint i,float x){y[i]=x;}

// Conversion once per shared tile versus once per SIMD fragment.
inline void stage4(threadgroup ushort* dst,ushort4 x){*reinterpret_cast<threadgroup ushort4*>(dst)=x;}
inline void stage4(threadgroup half* dst,half4 x){*reinterpret_cast<threadgroup half4*>(dst)=x;}
inline void stage4(threadgroup float* dst,float4 x){*reinterpret_cast<threadgroup float4*>(dst)=x;}
inline void stage4(threadgroup float* dst,ushort4 x){stage4(dst,as_type<float4>(uint4(x)<<16));}
template<uint BM,uint BN,uint BK,typename X,typename Y,bool Bias,uint Stripe=1,bool Snake=false,bool Contiguous=false,uint Pad=8,typename SA=X,typename SB=ushort,typename M=float,uint Scale=1,typename W=ushort,bool Rescale=false,bool Inline=false,bool NativeLoad=false,bool PingPong=false,bool PackedW=false,uint Direct=0,bool WideLoad=false,bool GateFusion=false,bool Q4=false,bool Q4Lut=false,uint GM=2,uint GN=2,bool PackedA=false,bool Packed8=false,uint Pair=0,uint Lookahead=0,bool FragmentPacked=false,bool FragmentWalk=false,bool FragmentPrefetch=false>
inline void gemm(device const X* x,device const W* w,
    device Y* y,device const ushort* bias,constant Shape& s,uint2 group,uint tid,uint sg,uint lane,
    threadgroup SA* a_storage,threadgroup SB* b_storage,device const float* sa=nullptr,device const float* sb=nullptr,device ushort* gate_trace=nullptr,device const ushort* silu=nullptr,device const uint* packed=nullptr,device const ushort* qs=nullptr,device const ushort* qb=nullptr) {
    constexpr uint TM=BM/(8*GM),TN=BN/(8*GN),THREADS=GM*GN*32,LD=BK+Pad,OC=GateFusion?BN/2:BN;
    // Reorder output tiles in row stripes to reuse the same weight
    // cache lines across adjacent workgroups. The tail stripe is compact.
    if constexpr(Stripe>1) {
        uint gx=(s.n+OC-1)/OC, gy=(s.m+BM-1)/BM;
        uint stripe=group.y/Stripe*Stripe, height=min(Stripe,gy-stripe);
        uint index=(group.y-stripe)*gx+group.x;
        group=uint2(index/height,stripe+index%height);
    }
    uint r0=group.y*BM,c0=group.x*OC;
    float correction=1.0f/float(Scale*Scale);
    float scale_a=Inline?1.0f/sa[group.y]:float(Scale);
    float scale_b=Inline?1.0f/sb[group.x]:float(Scale);
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    constexpr uint stride_m=Contiguous?8:8*GM,stride_n=Contiguous?8:8*GN;
    uint rm=(sg/GN)*(Contiguous?BM/GM:8)+fm,cn=(sg%GN)*(Contiguous?BN/GN:8)+fn;
    simdgroup_matrix<float,8,8> acc[TM][TN];
    #pragma clang loop unroll(full)
    for(uint i=0;i<TM;i++) {
        #pragma clang loop unroll(full)
        for(uint j=0;j<TN;j++) {
            acc[i][j].thread_elements()[0]=0.0f;
            acc[i][j].thread_elements()[1]=0.0f;
        }
    }
    // One vector per lane; keep the next packed K8 operand in registers.
    // Both addresses advance by 64 vectors per reduction tile.
    uint4 next_operand=uint4(0);
    device const uint4* cursor=nullptr;
    bool valid_operand=false;
    if constexpr(Lookahead){
        static_assert(BM==64 && BN==64 && BK==8 && THREADS==128 && PackedA && PackedW && PingPong && WideLoad);
        uint row=tid%64;
        valid_operand=tid<64 ? r0+row<s.m : c0+row<s.n;
        cursor=tid<64 ? reinterpret_cast<device const uint4*>(x)+group.y*(s.k/8)*64+row : reinterpret_cast<device const uint4*>(w)+group.x*(s.k/8)*64+row;
        if(valid_operand) next_operand=*cursor;
    }
    // One physical tile is shared by two interleaved row/column owners.
    // With a wider SIMD tile, read both owners into registers instead
    // of having two separate SIMD groups repeat the other operand load.
    device const uint4* frag_a=nullptr;
    device const uint4* frag_b=nullptr;
    if constexpr(FragmentPacked && FragmentWalk){
        frag_a=reinterpret_cast<device const uint4*>(x)+group.y*(s.k/8)*64+(sg/GN)*32+lane;
        frag_b=reinterpret_cast<device const uint4*>(w)+group.x*(s.k/8)*64+(sg%GN)*32+lane;
    }
    uint4 pref_a=uint4(0),pref_b=uint4(0),pref_b2=uint4(0);
    if constexpr(FragmentPrefetch){
        static_assert(FragmentPacked && FragmentWalk && GM==2 && GN==1);
        pref_a=*frag_a;pref_b=*frag_b;pref_b2=frag_b[32];
    }
    for(uint kk=0;kk<s.k;kk+=BK) {
        // With alternating storage, the previous iteration's readers
        // cannot race the current writes. The following barrier protects
        // both the current tile and reuse of the older tile.
        uint bank=PingPong?(kk/BK)&1:0;
        threadgroup SA* a_tile=a_storage+((Direct&1)?0:bank*BM*LD);
        threadgroup SB* b_tile=b_storage+((Direct&2)?0:bank*BN*LD);
        if constexpr(!PingPong && Direct!=3) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(Lookahead){
            uint r=tid%64;
            if(tid<64) *reinterpret_cast<threadgroup uint4*>(a_tile+r*LD)=next_operand;
            else *reinterpret_cast<threadgroup uint4*>(b_tile+r*LD)=next_operand;
            if constexpr(Lookahead==1){
                cursor+=64;
                if(valid_operand && kk+8<s.k) next_operand=*cursor;
            }
        }else if constexpr(WideLoad){
            // 128-bit contiguous loads. Each lane owns a full 8-element
            // reduction fragment; tail rows are zero-filled before MMA.
            for(uint p=tid;p<(BM+BN)*BK/8;p+=THREADS){
                if(p<BM*BK/8){
                    if constexpr(Direct&1) continue;
                    uint r=p/(BK/8),c=(p%(BK/8))*8;
                    uint ai=Packed8?(((r0+r)/64)*(s.k/8)+(kk+c)/8)*64*8+((r0+r)%64)*8:PackedA?((r0/BM)*(s.k/BK)+kk/BK)*BM*BK+r*BK+c:(r0+r)*s.k+kk+c;
                    uint4 z=r0+r<s.m?*reinterpret_cast<device const uint4*>(x+ai):uint4(0);
                    *reinterpret_cast<threadgroup uint4*>(a_tile+r*LD+c)=z;
                }else{
                    if constexpr(Direct&2) continue;
                    uint t=p-BM*BK/8,r=t/(BK/8),c=(t%(BK/8))*8;
                    uint wr=c0+(GateFusion?r%OC:r);
                    uint packed_row=wr+(GateFusion && r>=OC?s.n:0);
                    uint wi=Packed8?(((packed_row/64)*(s.k/8)+(kk+c)/8)*64*8+(packed_row%64)*8):PackedW?((c0/BN)*(s.k/BK)+kk/BK)*BN*BK+r*BK+c:(wr+(GateFusion && r>=OC?s.n:0))*s.k+kk+c;
                    uint4 z=wr<s.n?*reinterpret_cast<device const uint4*>(w+wi):uint4(0);
                    if constexpr(Pair&2){
                        // Adjacent lanes load adjacent weight rows; form
                        // 32-bit pairs of output columns for the MMA fragment.
                        uint4 partner=simd_shuffle_xor(z,1);
                        uint2 a=(r&1)?partner.zw:z.xy,b=(r&1)?z.zw:partner.xy;
                        uint4 pair=uint4((a.x&65535u)|(b.x<<16),(a.x>>16)|(b.x&0xffff0000u),(a.y&65535u)|(b.y<<16),(a.y>>16)|(b.y&0xffff0000u));
                        *reinterpret_cast<threadgroup uint4*>(b_tile+(r/2)*LD*2+(r&1)*8)=pair;
                    }else *reinterpret_cast<threadgroup uint4*>(b_tile+r*LD+c)=z;
                }
            }
        }else{
        if constexpr(!(Direct&1)) for(uint p=tid;p<BM*BK/4;p+=THREADS) {
            uint r=p/(BK/4),c=(p%(BK/4))*4;
            // K and shared stride are vector-aligned for this model.
            vec<X,4> a=(r0+r<s.m)?*reinterpret_cast<device const vec<X,4>*>(x+(r0+r)*s.k+kk+c):vec<X,4>(0);
            if constexpr(Scale!=1 || Inline) {
                *reinterpret_cast<threadgroup half4*>(a_tile+r*LD+c)=half4(as_type<float4>(uint4(a)<<16)*scale_a);
            }else stage4(a_tile+r*LD+c,a);
        }
        if constexpr(Q4){
            // One packed word expands to eight exactly rounded BF16
            // operands, reused by all SIMD groups in this workgroup.
            for(uint p=tid;p<BN*BK/8;p+=THREADS){
                uint r=p/(BK/8),c=(p%(BK/8))*8;
                ushort4 lo=0,hi=0;
                if(c0+r<s.n){
                    uint row=c0+r, col=kk+c;
                    uint word=packed[row*(s.k/8)+col/8];
                    uint g=row*(s.k/64)+col/64;
                    float a=Q4Lut?0.0f:bf(qs[g]),b=Q4Lut?0.0f:bf(qb[g]);
                    #pragma clang loop unroll(full)
                    for(uint j=0;j<4;j++){
                        if constexpr(Q4Lut){
                            lo[j]=qs[g*16+((word>>(4*j))&15U)];
                            hi[j]=qs[g*16+((word>>(4*j+16))&15U)];
                        }else{
                            lo[j]=to_bf(fma(float((word>>(4*j))&15U),a,b));
                            hi[j]=to_bf(fma(float((word>>(4*j+16))&15U),a,b));
                        }
                    }
                }
                stage4(b_tile+r*LD+c,lo);
                stage4(b_tile+r*LD+c+4,hi);
            }
        }else if constexpr(!(Direct&2)) for(uint p=tid;p<BN*BK/4;p+=THREADS) {
            uint r=p/(BK/4),c=(p%(BK/4))*4;
            uint wr=c0+(GateFusion?r%OC:r);
            uint wi=PackedW?((c0/BN)*(s.k/BK)+kk/BK)*BN*BK+r*BK+c:(wr+(GateFusion && r>=OC?s.n:0))*s.k+kk+c;
            vec<W,4> b=(wr<s.n)?*reinterpret_cast<device const vec<W,4>*>(w+wi):vec<W,4>(0);
            if constexpr(Scale!=1 || Inline) {
                *reinterpret_cast<threadgroup half4*>(b_tile+r*LD+c)=half4(as_type<float4>(uint4(b)<<16)*scale_b);
            }else stage4(b_tile+r*LD+c,b);
        }
        }
        if constexpr(Direct!=3) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(Lookahead==2){
            cursor+=64;
            if(valid_operand && kk+8<s.k) next_operand=*cursor;
        }

        #pragma clang loop unroll(full)
        for(uint k=0;k<BK;k+=8) {
            simdgroup_matrix<M,8,8> a[TM],b[TN];
            uint4 ap=uint4(0),bp=uint4(0),ap2=uint4(0),bp2=uint4(0);
            if constexpr(FragmentPacked){
                static_assert(BM==64 && BN==64 && BK==8 && (GM==1 || GM==2) && (GN==1 || GN==2) && Direct==3 && !Contiguous);
                uint tile=kk/8;
                device const uint4* aa=FragmentWalk?frag_a:reinterpret_cast<device const uint4*>(x)+(group.y*(s.k/8)+tile)*64+(sg/GN)*32+lane;
                device const uint4* bb=FragmentWalk?frag_b:reinterpret_cast<device const uint4*>(w)+(group.x*(s.k/8)+tile)*64+(sg%GN)*32+lane;
                if constexpr(FragmentPrefetch){
                    ap=pref_a;bp=pref_b;bp2=pref_b2;
                    frag_a+=64;frag_b+=64;
                    if(kk+8<s.k){pref_a=*frag_a;pref_b=*frag_b;pref_b2=frag_b[32];}
                }else{
                    ap=*aa;bp=*bb;
                    if constexpr(GM==1)ap2=aa[32];
                    if constexpr(GN==1)bp2=bb[32];
                    if constexpr(FragmentWalk){frag_a+=64;frag_b+=64;}
                }
            }

            #pragma clang loop unroll(full)
            for(uint i=0;i<TM;i++) {
                if constexpr(FragmentPacked){
                    half2 z=as_type<half2>(GM==1?((i&1)?ap2[i/2]:ap[i/2]):ap[i]);a[i].thread_elements()[0]=z.x;a[i].thread_elements()[1]=z.y;
                }else if constexpr(Direct&1){
                    uint row=r0+rm+i*stride_m;
                    uint ai=Packed8?((row/64)*(s.k/8)+(kk+k)/8)*512+(row%64)*8+fn:row*s.k+kk+k+fn;
                    vec<X,2> z=row<s.m?*reinterpret_cast<device const vec<X,2>*>(x+ai):vec<X,2>(0);
                    a[i].thread_elements()[0]=input_float(z[0]);
                    a[i].thread_elements()[1]=input_float(z[1]);
                }else if constexpr(NativeLoad){
                    simdgroup_load(a[i],a_tile+((sg/GN)*(BM/GM)+i*8)*LD+k,LD);
                }else{
                if constexpr(Pair&1){
                    half2 z=as_type<half2>(*reinterpret_cast<threadgroup uint*>(a_tile+(rm+i*stride_m)*LD+k+fn));
                    a[i].thread_elements()[0]=z.x;a[i].thread_elements()[1]=z.y;
                }else{
                a[i].thread_elements()[0]=input_float(a_tile[(rm+i*stride_m)*LD+k+fn]);
                a[i].thread_elements()[1]=input_float(a_tile[(rm+i*stride_m)*LD+k+fn+1]);}
                }
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<TN;j++) {
                if constexpr(FragmentPacked){
                    half2 z=as_type<half2>(GN==1?((j&1)?bp2[j/2]:bp[j/2]):bp[j]);b[j].thread_elements()[0]=z.x;b[j].thread_elements()[1]=z.y;
                }else if constexpr(Direct&2){
                    uint row=c0+cn+j*stride_n;
                    uint wi=Packed8?((row/64)*(s.k/8)+(kk+k)/8)*512+(row%64)*8+fm:row*s.k+kk+k+fm;
                    b[j].thread_elements()[0]=row<s.n?input_float(w[wi]):0;
                    b[j].thread_elements()[1]=row+1<s.n?input_float(w[wi+(Packed8?8:s.k)]):0;
                }else if constexpr(NativeLoad){
                    simdgroup_load(b[j],b_tile+((sg%GN)*(BN/GN)+j*8)*LD+k,LD,ulong2(0),true);
                }else{
                if constexpr(Pair&2){
                    uint col=cn+j*stride_n;
                    half2 z=as_type<half2>(*reinterpret_cast<threadgroup uint*>(b_tile+col*LD+fm*2));
                    b[j].thread_elements()[0]=z.x;b[j].thread_elements()[1]=z.y;
                }else{
                b[j].thread_elements()[0]=input_float(b_tile[(cn+j*stride_n)*LD+k+fm]);
                b[j].thread_elements()[1]=input_float(b_tile[(cn+j*stride_n+1)*LD+k+fm]);}
                }
            }
            if constexpr(Lookahead==3){
                cursor+=64;
                if(valid_operand && kk+8<s.k) next_operand=*cursor;
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<TM;i++) {
                #pragma clang loop unroll(full)
                for(uint j=0;j<TN;j++) {
                    uint col=Snake && (i&1)?TN-1-j:j;
                    simdgroup_multiply_accumulate(acc[i][col],a[i],b[col],acc[i][col]);
                }
            }
        }
    }
    if constexpr(GateFusion){
        // Each lane owns both corresponding gate and value fragments:
        // BN=64, non-contiguous fragment mapping, split at 32 columns.
        #pragma clang loop unroll(full)
        for(uint i=0;i<TM;i++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<TN/2;j++){
                uint r=r0+rm+i*stride_m,c=c0+cn+j*stride_n;
                if(r<s.m && c<s.n){
                    float gscale=1.0f,vscale=1.0f;
                    if constexpr(Rescale){gscale=sa[r/64]*sb[c/64];vscale=sa[r/64]*sb[(c+s.n)/64];}
                    #pragma clang loop unroll(full)
                    for(uint t=0;t<2;t++){
                        ushort g=to_bf(acc[i][j].thread_elements()[t]*gscale);
                        ushort v=to_bf(acc[i][j+TN/2].thread_elements()[t]*vscale);
                        if(gate_trace){gate_trace[r*2*s.n+c+t]=g;gate_trace[r*2*s.n+s.n+c+t]=v;}
                        y[r*s.n+c+t]=as_type<ushort>(bfloat(as_type<bfloat>(silu[g])*as_type<bfloat>(v)));
                    }
                }
            }
        }
    }else{
    #pragma clang loop unroll(full)
    for(uint i=0;i<TM;i++) {
        #pragma clang loop unroll(full)
        for(uint j=0;j<TN;j++) {
            uint r=r0+rm+i*stride_m,c=c0+cn+j*stride_n;
            if constexpr(Rescale) {if(r<s.m && c<s.n) correction=sa[r/64]*sb[c/64];}
            if constexpr(Pair&4){
                if(r<s.m && c<s.n){uint u=to_bf(acc[i][j].thread_elements()[0]*correction),v=to_bf(acc[i][j].thread_elements()[1]*correction);reinterpret_cast<device uint*>(y)[(r*s.n+c)/2]=u|(v<<16);}
            }else{
            if(r<s.m && c<s.n) store_gemm(y,r*s.n+c,Bias?acc[i][j].thread_elements()[0]*correction+bf(bias[c]):acc[i][j].thread_elements()[0]*correction);
            if(r<s.m && c+1<s.n) store_gemm(y,r*s.n+c+1,Bias?acc[i][j].thread_elements()[1]*correction+bf(bias[c+1]):acc[i][j].thread_elements()[1]*correction);
            }
        }
    }
    }
}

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

#ifdef NATIVE_GEMM_TUNING
kernel void gemm_fragment_packed(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device ushort* y [[buffer(2)]],device const float* sa [[buffer(3)]],device const float* sb [[buffer(4)]],constant Shape& s [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half a[1],b[1];
    gemm<64,64,8,half,ushort,false,4,true,false,0,half,half,half,1,half,true,false,false,false,true,3,true,false,false,false,2,2,true,true,0,0,true>(x,w,y,nullptr,s,group,tid,sg,lane,a,b,sa,sb);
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


// Preserve the BF16 rounding boundaries of the reference SiLU and multiply.
inline bfloat native_silu(bfloat g) {
    bfloat e=bfloat(exp(abs(float(g))));
    auto q=1/(1+e);
    bfloat sigmoid=bfloat(g<0?q:1-q);
    return g*sigmoid;
}
kernel void swiglu_bf16(device const ushort* input [[buffer(0)]],
    device ushort* output [[buffer(1)]],constant Shape& s [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if(i>=s.m*s.n) return;
    uint p=(i/s.n)*2*s.n+i%s.n;
    bfloat g=as_type<bfloat>(input[p]),v=as_type<bfloat>(input[p+s.n]);
    output[i]=as_type<ushort>(bfloat(native_silu(g)*v));
}
// There are only 65536 BF16 bit patterns. Generate the exact SiLU values
// with the same GPU arithmetic once, rather than approximating them.
kernel void silu_table(device ushort* table [[buffer(0)]],
    uint i [[thread_position_in_grid]]) {
    if(i<65536) table[i]=as_type<ushort>(native_silu(as_type<bfloat>(ushort(i))));
}
kernel void swiglu_table(device const ushort* input [[buffer(0)]],
    device ushort* output [[buffer(1)]],device const ushort* table [[buffer(2)]],
    constant Shape& s [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=s.m*s.n) return;
    uint p=(i/s.n)*2*s.n+i%s.n;
    output[i]=as_type<ushort>(bfloat(as_type<bfloat>(table[input[p]])*as_type<bfloat>(input[p+s.n])));
}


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
