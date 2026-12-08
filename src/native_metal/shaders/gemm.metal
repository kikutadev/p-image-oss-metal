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

