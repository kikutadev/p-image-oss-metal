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
