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

