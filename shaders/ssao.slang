import common;

// Half-resolution 12-tap contact-range SSAO (Reversed-Z D32_SFLOAT).
// Supports:
// - Prepass / G-Buffer octahedral packed normals (`flags & 2 == 0`) OR edge-preserving
//   depth-reconstructed normals (`flags & 2 != 0`).
// - Single-sample (`flags & 1 == 0`) AND MSAA 4x/8x Texture2DMS sample-0 reads (`flags & 1 != 0`).
// Outputs R16G16_SFLOAT: r = AO, g = linear eye distance (used by ssao_blur & Forward+ upsample
// so Forward+ never needs to sample the bound depth attachment!).
struct SsaoArgs {
    float4x4 invViewProj;
    float4 eyePosAndRadius;   // xyz = eyePos, w = world contact radius (0.45m)
    float4 screenSizeAndInv;  // xy = target (half-res) size, zw = 1 / target size
    float4 fullSizeAndInv;    // xy = full-res size, zw = 1 / full-res size
    uint32_t depthTexIdx;
    uint32_t normalTexIdx;
    uint32_t samplerIdx;
    uint32_t flags;           // bit0 = msaa > 1 (Texture2DMS), bit1 = reconstruct normal from depth
};

[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) { return fullscreenTriVS(vid); }

float3 reconstructWorldPos(float2 uv, float dep, float4x4 invVP) {
    float4 wp = mul(invVP, float4(uv * 2.0 - 1.0, dep, 1.0));
    return wp.xyz / max(wp.w, 1e-6);
}

float loadDepthPx(SsaoArgs* args, int2 px) {
    int2 maxPx = max(int2(args->fullSizeAndInv.xy) - int2(1, 1), int2(0, 0));
    int2 cpx = clamp(px, int2(0, 0), maxPx);
    if ((args->flags & 1u) != 0u) {
        return heapTex2DMS(args->depthTexIdx).Load(cpx, 0).r;
    }
    return heapTex2D(args->depthTexIdx).Load(int3(cpx, 0)).r;
}

float4 loadNormalPx(SsaoArgs* args, int2 px) {
    int2 maxPx = max(int2(args->fullSizeAndInv.xy) - int2(1, 1), int2(0, 0));
    int2 cpx = clamp(px, int2(0, 0), maxPx);
    if ((args->flags & 1u) != 0u) {
        return heapTex2DMS4(args->normalTexIdx).Load(cpx, 0);
    }
    return heapTex2D(args->normalTexIdx).Load(int3(cpx, 0));
}

// Edge-preserving world-space normal reconstruction from Reversed-Z depth using exact full-res
// texel centers (matching Load(cpx) bit-for-bit -> zero sub-texel mismatch / zero grazing stripes!).
float3 reconstructNormalFromDepth(SsaoArgs* args, int2 cpx, float3 P) {
    int2 maxPx = max(int2(args->fullSizeAndInv.xy) - int2(1, 1), int2(0, 0));
    float2 invFull = args->fullSizeAndInv.zw;

    int2 pxL = clamp(cpx + int2(-1, 0), int2(0, 0), maxPx);
    int2 pxR = clamp(cpx + int2( 1, 0), int2(0, 0), maxPx);
    int2 pxU = clamp(cpx + int2( 0,-1), int2(0, 0), maxPx);
    int2 pxD = clamp(cpx + int2( 0, 1), int2(0, 0), maxPx);

    float dL = loadDepthPx(args, pxL);
    float dR = loadDepthPx(args, pxR);
    float dU = loadDepthPx(args, pxU);
    float dD = loadDepthPx(args, pxD);

    float3 pL = (dL > 0.00001) ? reconstructWorldPos((float2(pxL) + 0.5) * invFull, dL, args->invViewProj) : (P + float3(100.0, 0.0, 0.0));
    float3 pR = (dR > 0.00001) ? reconstructWorldPos((float2(pxR) + 0.5) * invFull, dR, args->invViewProj) : (P + float3(100.0, 0.0, 0.0));
    float3 pU = (dU > 0.00001) ? reconstructWorldPos((float2(pxU) + 0.5) * invFull, dU, args->invViewProj) : (P + float3(0.0, 100.0, 0.0));
    float3 pD = (dD > 0.00001) ? reconstructWorldPos((float2(pxD) + 0.5) * invFull, dD, args->invViewProj) : (P + float3(0.0, 100.0, 0.0));

    float3 dxl = P - pL;
    float3 dxr = pR - P;
    float3 dx = (dot(dxl, dxl) < dot(dxr, dxr)) ? dxl : dxr;
    float3 dyu = P - pU;
    float3 dyd = pD - P;
    float3 dy = (dot(dyu, dyu) < dot(dyd, dyd)) ? dyu : dyd;

    float dxSq = dot(dx, dx);
    float dySq = dot(dy, dy);
    float3 toEye = normalize(args->eyePosAndRadius.xyz - P);
    if (dxSq < 1e-18 || dySq < 1e-18) {
        return toEye;
    }
    float3 n = cross(dx * rsqrt(dxSq), dy * rsqrt(dySq));
    float lenSq = dot(n, n);
    if (lenSq < 1e-6) {
        return toEye;
    }
    n *= rsqrt(lenSq);
    if (dot(n, toEye) < 0.0) {
        n = -n;
    }
    return n;
}

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    SsaoArgs* args = (SsaoArgs*)gPushPtr;

    int2 maxPx = max(int2(args->fullSizeAndInv.xy) - int2(1, 1), int2(0, 0));
    int2 cpx = clamp(int2(input.uv * args->fullSizeAndInv.xy), int2(0, 0), maxPx);
    float2 exactUv = (float2(cpx) + 0.5) * args->fullSizeAndInv.zw;

    float dep = loadDepthPx(args, cpx);
    if (dep <= 0.00001) {
        return float4(1.0, 0.0, 0.0, 1.0);
    }
    float3 worldPos = reconstructWorldPos(exactUv, dep, args->invViewProj);
    float eyeDist = length(args->eyePosAndRadius.xyz - worldPos);

    float3 N;
    if ((args->flags & 2u) != 0u || args->normalTexIdx == 0u) {
        N = reconstructNormalFromDepth(args, cpx, worldPos);
    } else {
        float4 nrm = loadNormalPx(args, cpx);
        if (nrm.w >= 0.5) {
            return float4(1.0, eyeDist, 0.0, 1.0);
        }
        N = octDecode(nrm.xy * 2.0 - 1.0);
    }

    if (eyeDist >= 24.0) {
        return float4(1.0, eyeDist, 0.0, 1.0);
    }

    float ign = frac(52.9829189 * frac(dot(input.pos.xy, float2(0.06711056, 0.00583715))));
    float ang0 = ign * 6.2831853;
    float aspect = args->screenSizeAndInv.x * args->screenSizeAndInv.w;
    float ssRad = clamp(0.14 / max(eyeDist, 0.38), 0.003, 0.032);
    float maxDist = max(args->eyePosAndRadius.w, 0.10);
    float maxDistSq = maxDist * maxDist;
    float invMaxDistSq = 1.0 / maxDistSq;

    float occ = 0.0;
    [unroll] for (int s = 0; s < 12; ++s) {
        float a = ang0 + float(s) * 2.3999632;
        float rFrac = sqrt((float(s) + 0.5) / 12.0);
        float2 ofs = float2(cos(a) / max(aspect, 0.5), sin(a)) * (ssRad * rFrac);
        float2 suv = clamp(exactUv + ofs, float2(0.001, 0.001), float2(0.999, 0.999));
        int2 spx = clamp(int2(suv * args->fullSizeAndInv.xy), int2(0, 0), maxPx);
        float2 sExactUv = (float2(spx) + 0.5) * args->fullSizeAndInv.zw;
        float sd = loadDepthPx(args, spx);
        if (sd > 0.00001) {
            float3 sp = reconstructWorldPos(sExactUv, sd, args->invViewProj);
            float3 diffP = sp - worldPos;
            float dSq = dot(diffP, diffP);
            if (dSq > 1e-5 && dSq < maxDistSq) {
                float dLen = sqrt(dSq);
                float rangeW = saturate(1.0 - dSq * invMaxDistSq);
                float3 nd = diffP / dLen;
                occ += saturate(dot(N, nd) - 0.12) * rangeW * rangeW;
            }
        }
    }

    float distFade = smoothstep(24.0, 12.0, eyeDist);
    float ao = saturate(1.0 - (occ / 12.0) * 3.1 * distFade);
    return float4(ao, eyeDist, 0.0, 1.0);
}
