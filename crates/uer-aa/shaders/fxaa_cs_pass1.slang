import aa_common;

// Faithful Microsoft MiniEngine Compute FXAA Pass 1 (FXAAPass1CS.hlsli):
// 8x8 workgroup with 10x10 groupshared luma cache + atomic dual-ended H/V work-queue compaction.
static const uint BOUNDARY_SIZE = 1u;
static const uint ROW_WIDTH = 8u + BOUNDARY_SIZE * 2u; // 10

groupshared float gs_LumaCache[100];

float rgbToLogLuma(float3 rgb) {
    float l = dot(rgb, float3(0.212671, 0.715160, 0.072169));
    return log2(1.0 + l * 15.0) * 0.25;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csMain(
    uint3 Gid  : SV_GroupID,
    uint  GI   : SV_GroupIndex,
    uint3 GTid : SV_GroupThreadID,
    uint3 DTid : SV_DispatchThreadID
) {
    FxaaCsPass1Args* args = (FxaaCsPass1Args*)gPushPtr;
    Texture2D colorTex = heapTex2D(args->srcTexIdx);
    RWTexture2D<float> lumaTex = heapRWFloat1(args->lumaUavIdx);
    int2 maxCoord = int2(int(args->width) - 1, int(args->height) - 1);

    // 50 of 64 threads load 2 pixels each -> fills entire 10x10 LDS luma tile (100 texels).
    if (GI < 50u) {
        int2 base = int2(Gid.xy * 8u) - int2(1, 1);
        int2 c1 = clamp(base + int2(int(GI % ROW_WIDTH), int(GI / ROW_WIDTH)), int2(0, 0), maxCoord);
        float l1 = rgbToLogLuma(colorTex.Load(int3(c1, 0)).rgb);
        lumaTex[uint2(c1)] = l1;
        gs_LumaCache[GI] = l1;

        uint lds2 = GI + 50u;
        int2 c2 = clamp(base + int2(int(lds2 % ROW_WIDTH), int(lds2 / ROW_WIDTH)), int2(0, 0), maxCoord);
        float l2 = rgbToLogLuma(colorTex.Load(int3(c2, 0)).rgb);
        lumaTex[uint2(c2)] = l2;
        gs_LumaCache[lds2] = l2;
    }

    GroupMemoryBarrierWithGroupSync();

    bool inBounds = (DTid.x < args->width && DTid.y < args->height);
    bool doH = false;
    bool doV = false;
    uint workHeader = 0u;
    uint gradDir = 0u;

    if (inBounds) {
        uint centerIdx = (GTid.x + BOUNDARY_SIZE) + (GTid.y + BOUNDARY_SIZE) * ROW_WIDTH;
        float lumaN = gs_LumaCache[centerIdx - ROW_WIDTH];
        float lumaW = gs_LumaCache[centerIdx - 1u];
        float lumaM = gs_LumaCache[centerIdx];
        float lumaE = gs_LumaCache[centerIdx + 1u];
        float lumaS = gs_LumaCache[centerIdx + ROW_WIDTH];

        float rangeMax = max(max(lumaN, lumaW), max(lumaE, max(lumaS, lumaM)));
        float rangeMin = min(min(lumaN, lumaW), min(lumaE, min(lumaS, lumaM)));
        float range = rangeMax - rangeMin;
        if (range >= args->params.x) {
            float lumaNW = gs_LumaCache[centerIdx - ROW_WIDTH - 1u];
            float lumaNE = gs_LumaCache[centerIdx - ROW_WIDTH + 1u];
            float lumaSW = gs_LumaCache[centerIdx + ROW_WIDTH - 1u];
            float lumaSE = gs_LumaCache[centerIdx + ROW_WIDTH + 1u];

            float lumaNS = lumaN + lumaS;
            float lumaWE = lumaW + lumaE;
            float lumaNWSW = lumaNW + lumaSW;
            float lumaNESE = lumaNE + lumaSE;
            float lumaSWSE = lumaSW + lumaSE;
            float lumaNWNE = lumaNW + lumaNE;

            float edgeHorz = abs(lumaNWSW - 2.0 * lumaW) + abs(lumaNS - 2.0 * lumaM) * 2.0 + abs(lumaNESE - 2.0 * lumaE);
            float edgeVert = abs(lumaSWSE - 2.0 * lumaS) + abs(lumaWE - 2.0 * lumaM) * 2.0 + abs(lumaNWNE - 2.0 * lumaN);

            float avgNeighborLuma = ((lumaNS + lumaWE) * 2.0 + lumaNWSW + lumaNESE) * (1.0 / 12.0);
            float subpixelShift = saturate(pow(smoothstep(0.0, 1.0, abs(avgNeighborLuma - lumaM) / range), 2.0) * args->params.y * 2.0);

            bool isHorz = edgeHorz >= edgeVert;
            float negGrad = (isHorz ? lumaN : lumaW) - lumaM;
            float posGrad = (isHorz ? lumaS : lumaE) - lumaM;
            gradDir = (abs(posGrad) >= abs(negGrad)) ? 1u : 0u;
            uint subpix = uint(subpixelShift * 254.0) & 0xFEu;
            workHeader = (DTid.y << 20) | (DTid.x << 8) | subpix | gradDir;
            doH = isHorz;
            doV = !isHorz;
        }
    }

    // Subgroup/wave-compacted global atomics: at most ONE atomic per 32-lane warp for H and ONE for V!
    uint32_t* workCount = (uint32_t*)args->workCountPtr;
    uint32_t* workQueue = (uint32_t*)args->workQueuePtr;
    uint32_t* colorQueue = (uint32_t*)args->colorQueuePtr;
    int2 px = int2(DTid.xy);

    uint hCount = WaveActiveCountBits(doH);
    uint hOff = WavePrefixCountBits(doH);
    uint hBase = 0u;
    if (hCount > 0u && WaveIsFirstLane()) {
        InterlockedAdd(workCount[0], hCount, hBase);
    }
    hBase = WaveReadLaneFirst(hBase);
    if (doH) {
        uint idx = hBase + hOff;
        if (idx < args->lastQueueIdx) {
            workQueue[idx] = workHeader;
            int2 nc = clamp(px + int2(0, int(gradDir) * 2 - 1), int2(0, 0), maxCoord);
            colorQueue[idx] = packRgba8(colorTex.Load(int3(nc, 0)));
        }
    }

    uint vCount = WaveActiveCountBits(doV);
    uint vOff = WavePrefixCountBits(doV);
    uint vBase = 0u;
    if (vCount > 0u && WaveIsFirstLane()) {
        InterlockedAdd(workCount[1], vCount, vBase);
    }
    vBase = WaveReadLaneFirst(vBase);
    if (doV) {
        uint idx = vBase + vOff;
        if (idx < args->lastQueueIdx) {
            uint slot = args->lastQueueIdx - idx;
            workQueue[slot] = workHeader;
            int2 nc = clamp(px + int2(int(gradDir) * 2 - 1, 0), int2(0, 0), maxCoord);
            colorQueue[slot] = packRgba8(colorTex.Load(int3(nc, 0)));
        }
    }
}
