import aa_common;
import smaa_core;

// Compute-Shader SMAA Pass 1: 8x8 workgroup with 12x12 groupshared luma cache (-2..+1 halo)
// so all 7 luma lookups per pixel (M, L, T, R, B, LL, TT) hit LDS instead of global VRAM!
static const uint SMAA_ROW = 12u; // 8 + 2 (left/top) + 1 (right/bottom) + 1 pad = 12x12 = 144
groupshared float gs_SmaaLuma[144];

[shader("compute")]
[numthreads(8, 8, 1)]
void csMain(
    uint3 Gid  : SV_GroupID,
    uint  GI   : SV_GroupIndex,
    uint3 GTid : SV_GroupThreadID,
    uint3 DTid : SV_DispatchThreadID
) {
    SmaaArgs* args = (SmaaArgs*)gPushPtr;
    Texture2D colorTex = heapTex2D(args->colorTexIdx);
    RWTexture2D<float2> edgesOut = heapRWFloat2(args->dstUavIdx);
    int2 maxCoord = int2(int(args->width) - 1, int(args->height) - 1);
    int2 tileBase = int2(Gid.xy * 8u) - int2(2, 2);
    static const float3 W = float3(0.2126, 0.7152, 0.0722);

    // 64 threads load 144 texels (2..3 loads/thread) into groupshared luma tile.
    for (uint idx = GI; idx < 144u; idx += 64u) {
        int2 c = clamp(tileBase + int2(int(idx % SMAA_ROW), int(idx / SMAA_ROW)), int2(0, 0), maxCoord);
        gs_SmaaLuma[idx] = dot(colorTex.Load(int3(c, 0)).rgb, W);
    }

    GroupMemoryBarrierWithGroupSync();

    if (DTid.x >= args->width || DTid.y >= args->height) {
        return;
    }

    uint cIdx = (GTid.x + 2u) + (GTid.y + 2u) * SMAA_ROW;
    float L = gs_SmaaLuma[cIdx];
    float Lleft = gs_SmaaLuma[cIdx - 1u];
    float Ltop  = gs_SmaaLuma[cIdx - SMAA_ROW];

    float4 delta;
    delta.xy = abs(L - float2(Lleft, Ltop));
    float2 edges = step(float2(SMAA_THRESHOLD, SMAA_THRESHOLD), delta.xy);
    if (dot(edges, float2(1.0, 1.0)) == 0.0) {
        edgesOut[DTid.xy] = float2(0.0, 0.0);
        return;
    }

    float Lright  = gs_SmaaLuma[cIdx + 1u];
    float Lbottom = gs_SmaaLuma[cIdx + SMAA_ROW];
    delta.zw = abs(L - float2(Lright, Lbottom));
    float2 maxDelta = max(delta.xy, delta.zw);

    float Lll = gs_SmaaLuma[cIdx - 2u];
    float Ltt = gs_SmaaLuma[cIdx - 2u * SMAA_ROW];
    delta.zw = abs(float2(Lleft, Ltop) - float2(Lll, Ltt));
    maxDelta = max(maxDelta, delta.zw);
    float finalDelta = max(maxDelta.x, maxDelta.y);
    edges *= step(finalDelta, SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR * delta.xy);
    edgesOut[DTid.xy] = edges;
}
