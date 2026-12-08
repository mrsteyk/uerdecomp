import aa_common;

// Faithful Microsoft MiniEngine Compute FXAA Pass 2 (FXAAPass2CS.hlsli):
// Dispatched via vkCmdDispatchIndirect separately for Horizontal (vertical==0) and Vertical (vertical==1) queues.
static const uint NUM_SAMPLES = 7u;
static const float s_SampleDistances[8] = {
    1.0, 2.5, 4.5, 6.5, 8.5, 10.5, 14.5, 22.5
};

[shader("compute")]
[numthreads(64, 1, 1)]
void csMain(uint3 DTid : SV_DispatchThreadID) {
    FxaaCsPass2Args* args = (FxaaCsPass2Args*)gPushPtr;
    uint32_t* workQueue = (uint32_t*)args->workQueuePtr;
    uint32_t* colorQueue = (uint32_t*)args->colorQueuePtr;

    uint itemIdx = (args->vertical != 0u) ? (args->lastQueueIdx - DTid.x) : DTid.x;
    uint workHeader = workQueue[itemIdx];
    if (workHeader == 0xFFFFFFFFu) {
        return;
    }

    uint2 st = uint2((workHeader >> 8) & 0xFFFu, (workHeader >> 20) & 0xFFFu);
    if (st.x >= args->width || st.y >= args->height) {
        return;
    }
    uint gradDir = workHeader & 1u;
    float subpix = float(workHeader & 0xFEu) * (0.5 / 254.0);

    Texture2D lumaTex = heapTex2D(args->lumaTexIdx);
    SamplerState smpLin = heapSampler(args->linearSamplerIdx);
    RWTexture2D<float4> dstTex = heapRWFloat4(args->dstUavIdx);

    float2 rcpSize = args->rcpFrame.xy;
    int2 maxCoord = int2(int(args->width) - 1, int(args->height) - 1);
    int2 nextCoord = (args->vertical != 0u)
        ? clamp(int2(st) + int2(int(gradDir) * 2 - 1, 0), int2(0, 0), maxCoord)
        : clamp(int2(st) + int2(0, int(gradDir) * 2 - 1), int2(0, 0), maxCoord);

    float nextLuma = lumaTex.Load(int3(nextCoord, 0)).r;
    float thisLuma = lumaTex.Load(int3(int2(st), 0)).r;
    float centerLuma = (nextLuma + thisLuma) * 0.5;
    float gradSgn = sign(nextLuma - thisLuma);
    float gradMag = abs(nextLuma - thisLuma) * 0.25;

    float2 startUV = (args->vertical != 0u)
        ? (float2(st) + float2(float(gradDir), 0.5)) * rcpSize
        : (float2(st) + float2(0.5, float(gradDir))) * rcpSize;
    float2 stepDir = (args->vertical != 0u) ? float2(0.0, rcpSize.y) : float2(rcpSize.x, 0.0);

    float negDist = s_SampleDistances[NUM_SAMPLES];
    float posDist = s_SampleDistances[NUM_SAMPLES];
    bool negGood = false;
    bool posGood = false;

    [unroll] for (uint iter = 0u; iter < NUM_SAMPLES; ++iter) {
        float dist = s_SampleDistances[iter];
        float2 negUV = startUV - stepDir * dist;
        float2 posUV = startUV + stepDir * dist;

        float negGrad = lumaTex.SampleLevel(smpLin, negUV, 0.0).r - centerLuma;
        if (abs(negGrad) >= gradMag && dist < negDist) {
            negDist = dist;
            negGood = sign(negGrad) == gradSgn;
        }
        float posGrad = lumaTex.SampleLevel(smpLin, posUV, 0.0).r - centerLuma;
        if (abs(posGrad) >= gradMag && dist < posDist) {
            posDist = dist;
            posGood = sign(posGrad) == gradSgn;
        }
    }

    float pixelShift = 0.5 - min(negDist, posDist) / (posDist + negDist);
    bool goodSpan = (negDist < posDist) ? negGood : posGood;
    pixelShift = max(subpix, goodSpan ? pixelShift : 0.0);

    if (pixelShift > 0.01) {
        float4 cur = dstTex[st];
        float4 nb = unpackRgba8(colorQueue[itemIdx]);
        dstTex[st] = float4(lerp(cur.rgb, nb.rgb, pixelShift), cur.a);
    }
}
