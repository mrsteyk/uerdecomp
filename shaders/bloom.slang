import common;

// Half-resolution HDR Bloom (Karis-weighted soft-knee prefilter + separable 11-tap Gaussian blur).
struct BloomArgs {
    float4 stepUvAndParams; // xy = texel step (prefilter: 1/hdrSize, blur: dir/bloomSize), z = threshold, w = knee
    uint32_t srcTexIdx;
    uint32_t samplerIdx;
    uint32_t mode;          // 0 = prefilter, 1 = separable blur
    uint32_t pad0;
};

[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) { return fullscreenTriVS(vid); }

float luma709(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 softThreshold(float3 c, float threshold, float knee) {
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-5);
    float contrib = max(soft, br - threshold) / max(br, 1e-5);
    return c * saturate(contrib);
}

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    BloomArgs* args = (BloomArgs*)gPushPtr;
    SamplerState smp = heapSampler(args->samplerIdx);
    Texture2D src = heapTex2D(args->srcTexIdx);

    if (args->mode == 0u) {
        // 4-tap box downsample with Karis firefly suppression + soft knee extraction.
        float2 t = args->stepUvAndParams.xy;
        float3 c0 = max(src.SampleLevel(smp, input.uv + float2(-0.5, -0.5) * t, 0.0).rgb, 0.0);
        float3 c1 = max(src.SampleLevel(smp, input.uv + float2( 0.5, -0.5) * t, 0.0).rgb, 0.0);
        float3 c2 = max(src.SampleLevel(smp, input.uv + float2(-0.5,  0.5) * t, 0.0).rgb, 0.0);
        float3 c3 = max(src.SampleLevel(smp, input.uv + float2( 0.5,  0.5) * t, 0.0).rgb, 0.0);

        float w0 = 1.0 / (1.0 + luma709(c0));
        float w1 = 1.0 / (1.0 + luma709(c1));
        float w2 = 1.0 / (1.0 + luma709(c2));
        float w3 = 1.0 / (1.0 + luma709(c3));
        float3 avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-5);
        // Clamp extreme specular spikes before bloom so single subpixels never flash.
        avg = min(avg, float3(12.0, 12.0, 12.0));
        float3 bloom = softThreshold(avg, args->stepUvAndParams.z, args->stepUvAndParams.w);
        return float4(bloom, 1.0);
    }

    // Mode 1: Wide separable 11-tap Gaussian blur (linearly-filtered dual-tap offsets).
    static const float offs[6] = { 0.0, 1.4, 3.2, 5.1, 7.2, 9.5 };
    static const float wts[6]  = { 0.180, 0.160, 0.115, 0.072, 0.040, 0.023 };
    float2 stepUv = args->stepUvAndParams.xy;
    float3 acc = src.SampleLevel(smp, input.uv, 0.0).rgb * wts[0];
    [unroll] for (int i = 1; i < 6; ++i) {
        float2 d = stepUv * offs[i];
        acc += src.SampleLevel(smp, clamp(input.uv + d, float2(0.001, 0.001), float2(0.999, 0.999)), 0.0).rgb * wts[i];
        acc += src.SampleLevel(smp, clamp(input.uv - d, float2(0.001, 0.001), float2(0.999, 0.999)), 0.0).rgb * wts[i];
    }
    return float4(max(acc, 0.0), 1.0);
}
