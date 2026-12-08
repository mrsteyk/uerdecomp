// Shared Slang descriptor-heap helpers & push-data structs for uer-aa.

[[vk::push_constant]]
uint64_t gPushPtr;

Texture2D heapTex2D(uint32_t idx) {
    return DescriptorHandle<Texture2D>(uint2(idx, 0));
}

SamplerState heapSampler(uint32_t idx) {
    return DescriptorHandle<SamplerState>(uint2(idx, 0));
}

RWTexture2D<float4> heapRWFloat4(uint32_t idx) {
    return DescriptorHandle<RWTexture2D<float4>>(uint2(idx, 0));
}

RWTexture2D<float2> heapRWFloat2(uint32_t idx) {
    return DescriptorHandle<RWTexture2D<float2>>(uint2(idx, 0));
}

RWTexture2D<float> heapRWFloat1(uint32_t idx) {
    return DescriptorHandle<RWTexture2D<float>>(uint2(idx, 0));
}

struct FullscreenVSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

FullscreenVSOut makeFullscreenTri(uint vid) {
    static const float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    FullscreenVSOut o;
    o.pos = float4(pos[vid], 0.0, 1.0);
    o.uv  = pos[vid] * 0.5 + 0.5;
    return o;
}

float rgbLuma(float3 rgb) {
    return dot(rgb, float3(0.299, 0.587, 0.114));
}

uint packRgba8(float4 c) {
    uint4 u = uint4(saturate(c) * 255.0 + 0.5);
    return u.r | (u.g << 8) | (u.b << 16) | (u.a << 24);
}

float4 unpackRgba8(uint p) {
    return float4(
        float(p & 0xFFu),
        float((p >> 8) & 0xFFu),
        float((p >> 16) & 0xFFu),
        float((p >> 24) & 0xFFu)
    ) * (1.0 / 255.0);
}

struct FxaaPsArgs {
    float4 rcpFrame;
    float4 params;
    uint32_t srcTexIdx;
    uint32_t linearSamplerIdx;
    uint32_t pad0;
    uint32_t pad1;
};

struct FxaaCsPass1Args {
    float4 rcpFrame;
    float4 params;
    uint64_t workCountPtr;
    uint64_t workQueuePtr;
    uint64_t colorQueuePtr;
    uint32_t srcTexIdx;
    uint32_t lumaUavIdx;
    uint32_t width;
    uint32_t height;
    uint32_t lastQueueIdx;
    uint32_t pad0;
};

struct FxaaCsResolveArgs {
    uint64_t indirectPtr;
    uint64_t workQueuePtr;
    uint64_t workCountPtr;
    uint32_t lastQueueIdx;
    uint32_t pad0;
};

struct FxaaCsPass2Args {
    float4 rcpFrame;
    uint64_t workQueuePtr;
    uint64_t colorQueuePtr;
    uint32_t lumaTexIdx;
    uint32_t dstUavIdx;
    uint32_t linearSamplerIdx;
    uint32_t lastQueueIdx;
    uint32_t vertical;
    uint32_t width;
    uint32_t height;
    uint32_t pad0;
};

struct SmaaArgs {
    float4 rtMetrics;
    uint32_t colorTexIdx;
    uint32_t edgesTexIdx;
    uint32_t blendTexIdx;
    uint32_t areaTexIdx;
    uint32_t searchTexIdx;
    uint32_t dstUavIdx;
    uint32_t linearSamplerIdx;
    uint32_t pointSamplerIdx;
    uint32_t width;
    uint32_t height;
    uint32_t pad0;
    uint32_t pad1;
};
