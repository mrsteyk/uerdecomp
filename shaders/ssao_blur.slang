import common;

// Separable 9-tap depth- and normal-aware bilateral blur for SSAO (R16G16_SFLOAT: r=ao, g=eyeDist).
// Supports both packed-normal bilateral weights and depth-only bilateral weights (when normalTexIdx==0),
// as well as MSAA 4x/8x Texture2DMS sample-0 normals.
struct SsaoBlurArgs {
    float4 stepUvAndFullSize; // xy = texel step direction (H or V), zw = full-res width, height
    uint32_t aoTexIdx;
    uint32_t normalTexIdx;    // 0 = depth-only bilateral blur (depth-reconstructed SSAO)
    uint32_t samplerIdx;
    uint32_t flags;           // bit0 = msaa > 1 (Texture2DMS normal)
};

[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) { return fullscreenTriVS(vid); }

float3 sampleNormalBlur(SsaoBlurArgs* args, SamplerState smp, float2 uv) {
    float4 nrm;
    if ((args->flags & 1u) != 0u) {
        int2 maxPx = max(int2(args->stepUvAndFullSize.zw) - int2(1, 1), int2(0, 0));
        int2 px = clamp(int2(uv * args->stepUvAndFullSize.zw), int2(0, 0), maxPx);
        nrm = heapTex2DMS4(args->normalTexIdx).Load(px, 0);
    } else {
        nrm = heapTex2D(args->normalTexIdx).SampleLevel(smp, uv, 0.0);
    }
    return octDecode(nrm.xy * 2.0 - 1.0);
}

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    SsaoBlurArgs* args = (SsaoBlurArgs*)gPushPtr;
    SamplerState smp = heapSampler(args->samplerIdx);

    float2 center = heapTex2D(args->aoTexIdx).SampleLevel(smp, input.uv, 0.0).rg;
    float centerAo = center.r;
    float centerDist = center.g;
    if (centerDist <= 0.0001) {
        return float4(1.0, 0.0, 0.0, 1.0);
    }

    bool useNorm = args->normalTexIdx != 0u;
    float3 centerN = useNorm ? sampleNormalBlur(args, smp, input.uv) : float3(0.0, 1.0, 0.0);

    static const float weights[5] = { 0.162, 0.152, 0.122, 0.092, 0.052 };
    float acc = centerAo * weights[0];
    float totalW = weights[0];
    float2 stepUv = args->stepUvAndFullSize.xy;

    [unroll] for (int i = 1; i <= 4; ++i) {
        float wSpatial = weights[i];
        [unroll] for (int s = -1; s <= 1; s += 2) {
            float2 suv = clamp(input.uv + stepUv * float(i * s), float2(0.001, 0.001), float2(0.999, 0.999));
            float2 samp = heapTex2D(args->aoTexIdx).SampleLevel(smp, suv, 0.0).rg;
            if (samp.g > 0.0001) {
                float dDiff = abs(centerDist - samp.g);
                float wDepth = exp(-dDiff * (useNorm ? 7.5 : 9.5));
                float wNorm = 1.0;
                if (useNorm) {
                    float3 sN = sampleNormalBlur(args, smp, suv);
                    wNorm = pow(saturate(dot(centerN, sN)), 8.0);
                }
                float w = wSpatial * wDepth * wNorm;
                acc += samp.r * w;
                totalW += w;
            }
        }
    }

    float ao = acc / max(totalW, 1e-5);
    return float4(ao, centerDist, 0.0, 1.0);
}
