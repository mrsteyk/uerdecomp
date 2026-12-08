import common;

// Forward+ Pass 3: Single-Pass Opaque PBR Shading (Depth=EQUAL, MSAA 1x/4x/8x, ReBAR MDI).
// Evaluates exact UER Input.fx + PBR.fx + Shade.fx + ColorCorrection.fx (faithful SDR) OR
// HDR + Tokuyoshi/Kaplanyan analytic specular AA (modern HDR, no TAA!) using per-tile culled lights.
struct ForwardPlusFrameArgs {
    float4 aoSizeAndInv;     // xy = halfW, halfH, zw = 1/halfW, 1/halfH
    float4 fullSizeAndInv;   // xy = fullW, fullH, zw = 1/fullW, 1/fullH
    uint64_t drawsPtr;
    uint64_t lightsPtr;
    uint64_t tileListPtr;
    uint32_t lightCount;
    uint32_t tilesX;
    uint32_t tilesY;
    uint32_t linearSamplerIdx;
    uint32_t hdrMode;          // 0 = faithful UER SDR (ColorCorrection.fx), 1 = unclamped HDR + Specular AA
    uint32_t aoTexIdx;         // 0 = SSAO disabled; else R16G16_SFLOAT (r=ao, g=eyeDist)
    uint32_t aoNormalTexIdx;   // 0 = depth-reconstructed SSAO (depth-only upsample); else prepass normal
    uint32_t nearestSamplerIdx;
    uint32_t msaaSamples;      // 1, 4, or 8
    uint32_t pad0;
};
struct VSOut {
    float4 pos       : SV_Position;
    float3 worldPos  : TEXCOORD0;
    float3 worldNorm : TEXCOORD1;
    float2 uv0       : TEXCOORD2;
    float4 vcolor    : TEXCOORD3;
    float4 tangent   : TEXCOORD4;
    nointerpolation uint32_t drawId : TEXCOORD5;
};

[shader("vertex")]
VSOut vsMain(uint vid : SV_VertexID, uint drawId : SV_DrawIndex) {
    ForwardPlusFrameArgs* frame = (ForwardPlusFrameArgs*)gPushPtr;
    Draw3DArgs* args = ((Draw3DArgs*)frame->drawsPtr) + drawId;
    PackedVertex3D* vb = (PackedVertex3D*)args->vertexBufPtr;
    PackedVertex3D v = vb[vid];
    SkinnedVertex sv = loadSkinnedVertex(args, v, vid);
    float4 wp = mul(args->world, float4(sv.pos, 1.0));
    VSOut o;
    o.pos = mul(args->viewProj, wp);
    o.worldPos = wp.xyz;
    o.worldNorm = normalize(mul((float3x3)args->world, sv.normal));
    o.uv0 = unpackHalf2(v.uv0Half);
    o.vcolor = unpackRgba8(v.colorRgba);
    o.tangent = float4(normalize(mul((float3x3)args->world, sv.tangent.xyz)), sv.tangent.w);
    o.drawId = drawId;
    return o;
}

[shader("fragment")]
float4 fsMain(VSOut input) : SV_Target {
    ForwardPlusFrameArgs* frame = (ForwardPlusFrameArgs*)gPushPtr;
    Draw3DArgs* args = ((Draw3DArgs*)frame->drawsPtr) + input.drawId;
    SamplerState smp = heapSampler(args->samplerIdx);
    SamplerState smpLin = heapSampler(frame->linearSamplerIdx);

    float4 albedo = args->entityColor * input.vcolor;
    if ((args->flags & 1u) != 0u) {
        albedo *= heapTex2D(args->diffuseTexIdx).Sample(smp, input.uv0);
    }
    if (albedo.a < 0.5) {
        discard;
    }

    float3 N = sampleWorldNormal(args, smp, input.worldNorm, input.tangent, input.uv0);
    float2 rm = sampleRoughMetal(args, smp, input.uv0, N, frame->hdrMode != 0u || (args->flags & 1024u) != 0u);
    float rough = rm.x;
    float metal = rm.y;
    float3 diffRgb = albedo.rgb * (1.0 - metal);
    bool fullbright = (args->flags & 32u) != 0u;
    float3 amb = fullbright ? float3(1.0, 1.0, 1.0) : args->ambientAndFogNear.rgb;
    float3 color = applyBaseEmissiveAndIbl(
        args, smp, input.worldPos, N, input.worldNorm, input.tangent, input.uv0,
        albedo.rgb, diffRgb, metal, rough, amb, fullbright
    );
    float3 toEyeVec = args->eyePosAndFlags.xyz - input.worldPos;
    float eyeDist = length(toEyeVec);

    if (!fullbright) {
        float3 F0 = lerp(float3(0.07, 0.07, 0.07), albedo.rgb, metal);
        float3 eyeVector = toEyeVec / max(eyeDist, 1e-5);

        // 4-tap bilateral upsample of half-res SSAO (supports both prepass-normal and depth-reconstructed modes,
        // and works with MSAA 1x/4x/8x without reading the bound depth attachment!).
        float ao = 1.0;
        if (eyeDist < 24.0 && frame->aoTexIdx != 0u) {
            SamplerState smpNear = heapSampler(frame->nearestSamplerIdx);
            float2 screenUv = input.pos.xy * frame->fullSizeAndInv.zw;
            float2 halfSize = frame->aoSizeAndInv.xy;
            float2 invHalf = frame->aoSizeAndInv.zw;
            float2 baseUv = (floor(screenUv * halfSize - 0.5) + 0.5) * invHalf;
            bool useNorm = frame->aoNormalTexIdx != 0u;
            int2 maxPx = max(int2(frame->fullSizeAndInv.xy) - int2(1, 1), int2(0, 0));
            float totalAo = 0.0;
            float totalW = 1e-5;
            [unroll] for (int ty = 0; ty < 2; ++ty) {
                [unroll] for (int tx = 0; tx < 2; ++tx) {
                    float2 suv = clamp(baseUv + float2(float(tx), float(ty)) * invHalf, invHalf * 0.5, 1.0 - invHalf * 0.5);
                    float2 sAoDist = heapTex2D(frame->aoTexIdx).SampleLevel(smpNear, suv, 0.0).rg;
                    if (sAoDist.g > 0.0001) {
                        float w = 1.0 / (0.015 + abs(eyeDist - sAoDist.g));
                        if (useNorm) {
                            float4 sn4 = (frame->msaaSamples > 1u)
                                ? heapTex2DMS4(frame->aoNormalTexIdx).Load(clamp(int2(suv * frame->fullSizeAndInv.xy), int2(0, 0), maxPx), 0)
                                : heapTex2D(frame->aoNormalTexIdx).SampleLevel(smpNear, suv, 0.0);
                            float3 sN = octDecode(sn4.xy * 2.0 - 1.0);
                            w *= pow(saturate(dot(N, sN)), 12.0);
                        }
                        totalAo += sAoDist.r * w;
                        totalW += w;
                    }
                }
            }
            ao = saturate(totalAo / totalW);
            color *= ao;
        }

        if (frame->lightsPtr != 0 && frame->lightCount > 0u && frame->tileListPtr != 0) {
            uint tileX = min(uint(input.pos.x) >> 4, frame->tilesX - 1u);
            uint tileY = min(uint(input.pos.y) >> 4, frame->tilesY - 1u);
            TileLights* tile = ((TileLights*)frame->tileListPtr) + (tileY * frame->tilesX + tileX);
            DeferredLight* lights = (DeferredLight*)frame->lightsPtr;
            uint count = min(tile->count, 63u);
            for (uint ti = 0u; ti < count; ++ti) {
                uint lidx = tile->indices[ti];
                color += uerEvalSingleLight(lights[lidx], input.worldPos, N, eyeVector, rough, F0, diffRgb, smpLin) * lerp(1.0, ao, 0.30);
            }
        } else if (frame->lightCount == 0u) {
            float3 keyL = normalize(float3(0.30, 0.85, 0.42));
            color += diffRgb * max(dot(N, keyL), 0.0) * 0.22 * lerp(1.0, ao, 0.30);
        }
    }

    if ((args->flags & 16u) != 0u) {
        float fogNear = args->ambientAndFogNear.w;
        float fogFar  = max(args->fogColorAndFar.w, fogNear + 0.001);
        float f = saturate((eyeDist - fogNear) / (fogFar - fogNear));
        color = lerp(color, args->fogColorAndFar.rgb, f);
    }

    if (frame->hdrMode != 0u) {
        return float4(max(color, 0.0), 1.0);
    }
    return float4(uerColorCorrection(color, input.pos.xy), 1.0);
}
