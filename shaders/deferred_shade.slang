import common;

// Fullscreen deferred PBR resolve pass porting UER's Shade.fx + PBR.fx + ColorCorrection.fx.
struct DeferredShadeArgs {
    float4x4 invViewProj;
    float4 eyePosAndFogNear; // xyz = eyePos, w = fogNear
    float4 fogColorAndFar;   // rgb = fogColor, w = fogFar
    float4 clearColor;       // rgb = background color when fog disabled
    float4 aoSizeAndInv;     // xy = half-res AO size, zw = 1 / half-res AO size
    uint64_t lightsPtr;      // Untyped GPU pointer to DeferredLight[]
    uint32_t lightCount;
    uint32_t albedoTexIdx;
    uint32_t normalTexIdx;
    uint32_t emissiveTexIdx;
    uint32_t depthTexIdx;
    uint32_t samplerIdx;       // nearest_clamp for G-Buffer
    uint32_t fogEnabled;
    uint32_t linearSamplerIdx; // linear_clamp for RampMap / SpotMap / AO
    uint32_t aoTexIdx;         // blurred half-res SSAO R8_UNORM
    uint32_t hdrMode;          // 0 = true UER SDR (ColorCorrection.fx), 1 = unclamped HDR for bloom+tonemap
};

[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) { return fullscreenTriVS(vid); }

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    DeferredShadeArgs* args = (DeferredShadeArgs*)gPushPtr;
    SamplerState smp = heapSampler(args->samplerIdx);
    SamplerState smpLin = heapSampler(args->linearSamplerIdx);

    // Reversed-Z D32_SFLOAT: far plane = 0.0, near plane = 1.0
    float dep = heapTex2D(args->depthTexIdx).SampleLevel(smp, input.uv, 0.0).r;
    if (dep <= 0.00001) {
        // Match UER Fog.fx: empty / far-clipped / culled doorway void uses FogColor when fog is active,
        // passed through the exact same color correction / HDR tonemap as fogged walls (zero black void seam!).
        float3 bg = (args->fogEnabled != 0u) ? args->fogColorAndFar.rgb : args->clearColor.rgb;
        if (args->hdrMode == 0u) {
            bg = uerColorCorrection(bg, input.pos.xy);
        }
        return float4(bg, 1.0);
    }
    float4 alb = heapTex2D(args->albedoTexIdx).SampleLevel(smp, input.uv, 0.0);
    float4 nrm = heapTex2D(args->normalTexIdx).SampleLevel(smp, input.uv, 0.0);
    float4 emi = heapTex2D(args->emissiveTexIdx).SampleLevel(smp, input.uv, 0.0);

    float3 color = emi.rgb;
    float3 N = octDecode(nrm.xy * 2.0 - 1.0);
    float rough = clamp(nrm.z, 0.004, 1.0);
    float fullbright = nrm.w;
    float metal = clamp(alb.w, 0.03, 0.95);

    float4 ndc = float4(input.uv * 2.0 - 1.0, dep, 1.0);
    float4 wp4 = mul(args->invViewProj, ndc);
    float3 worldPos = wp4.xyz / max(wp4.w, 1e-6);
    float3 toEyeVec = args->eyePosAndFogNear.xyz - worldPos;
    float eyeDist = length(toEyeVec);
    float3 eyeVector = toEyeVec / max(eyeDist, 1e-5);

    // 4-tap depth/normal-aware bilateral upsample from the pre-blurred half-res SSAO texture
    // (matches UER SSAO.fx FinalProcess: silky smooth in corners, razor sharp across silhouettes!).
    float ao = 1.0;
    if (fullbright < 0.5 && eyeDist < 24.0 && args->aoTexIdx != 0u) {
        float2 halfSize = args->aoSizeAndInv.xy;
        float2 invHalf = args->aoSizeAndInv.zw;
        float2 baseUv = (floor(input.uv * halfSize - 0.5) + 0.5) * invHalf;
        float totalAo = 0.0;
        float totalW = 1e-5;
        [unroll] for (int ty = 0; ty < 2; ++ty) {
            [unroll] for (int tx = 0; tx < 2; ++tx) {
                float2 suv = clamp(baseUv + float2(float(tx), float(ty)) * invHalf, invHalf * 0.5, 1.0 - invHalf * 0.5);
                float2 sAoDist = heapTex2D(args->aoTexIdx).SampleLevel(smp, suv, 0.0).rg;
                if (sAoDist.g > 0.0001) {
                    float3 sN = octDecode(heapTex2D(args->normalTexIdx).SampleLevel(smp, suv, 0.0).xy * 2.0 - 1.0);
                    float w = pow(saturate(dot(N, sN)), 12.0) / (0.015 + abs(eyeDist - sAoDist.g));
                    totalAo += sAoDist.r * w;
                    totalW += w;
                }
            }
        }
        ao = saturate(totalAo / totalW);
        color *= ao;
    }
    float3 diffColor = alb.rgb * (1.0 - metal);
    float3 F0 = lerp(float3(0.07, 0.07, 0.07), alb.rgb, metal);
    if (fullbright < 0.5) {
        if (args->lightsPtr != 0 && args->lightCount > 0u) {
            DeferredLight* lights = (DeferredLight*)args->lightsPtr;
            uint count = min(args->lightCount, 128u);
            for (uint i = 0; i < count; ++i) {
                color += uerEvalSingleLight(lights[i], worldPos, N, eyeVector, rough, F0, diffColor, smpLin) * lerp(1.0, ao, 0.30);
            }
        } else {
            // Fallback subtle key light ONLY when zero scene lights exist (e.g. unlit viewer/test)
            float3 keyL = normalize(float3(0.30, 0.85, 0.42));
            color += diffColor * max(dot(N, keyL), 0.0) * 0.22;
        }
    }

    if (args->fogEnabled != 0u) {
        float fogNear = args->eyePosAndFogNear.w;
        float fogFar  = max(args->fogColorAndFar.w, fogNear + 0.001);
        float f = saturate((eyeDist - fogNear) / (fogFar - fogNear));
        color = lerp(color, args->fogColorAndFar.rgb, f);
    }

    if (args->hdrMode != 0u) {
        // HDR mode: preserve full scene-referred radiance (> 1.0) for Bloom + AgX/ACES/PBR-Neutral/Reinhard pass.
        return float4(max(color, 0.0), 1.0);
    }
    // Default: True UER look (exact ColorCorrection.fx: Offset=-0.0090, Saturation=1.4 + anti-banding dither).
    return float4(uerColorCorrection(color, input.pos.xy), 1.0);
}
