// Reference erfinv polynomial and evaluation order from MLX 0.32.2,
// Copyright 2023 Apple Inc. (MIT); see third-party/MLX-LICENSE.
kernel void normal_from_bits(device const uint* x [[buffer(0)]],
    device float* y [[buffer(1)]],constant Shape& s [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if(i>=s.m) return;
    float u=min(float(x[i])/4294967296.0f,as_type<float>(0x3f7fffffU));
    float a=2.0f*u+as_type<float>(0xbf7fffffU);
    float t=metal::precise::log(metal::fma(a,-a,1.0f));
    float p;
    if (metal::abs(t)>6.125f) {
        p=3.03697567e-10f;
        p=metal::fma(p,t,2.93243101e-8f);
        p=metal::fma(p,t,1.22150334e-6f);
        p=metal::fma(p,t,2.84108955e-5f);
        p=metal::fma(p,t,3.93552968e-4f);
        p=metal::fma(p,t,3.02698812e-3f);
        p=metal::fma(p,t,4.83185798e-3f);
        p=metal::fma(p,t,-2.64646143e-1f);
        p=metal::fma(p,t,8.40016484e-1f);
    } else {
        p=5.43877832e-9f;
        p=metal::fma(p,t,1.43285448e-7f);
        p=metal::fma(p,t,1.22774793e-6f);
        p=metal::fma(p,t,1.12963626e-7f);
        p=metal::fma(p,t,-5.61530760e-5f);
        p=metal::fma(p,t,-1.47697632e-4f);
        p=metal::fma(p,t,2.31468678e-3f);
        p=metal::fma(p,t,1.15392581e-2f);
        p=metal::fma(p,t,-2.32015476e-1f);
        p=metal::fma(p,t,8.86226892e-1f);
    }
    y[i]=(a*p)*1.4142135623730951f;
}
