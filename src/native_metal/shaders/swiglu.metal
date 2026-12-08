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


