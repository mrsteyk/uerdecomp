import aa_common;
import smaa_core;

// Compute-Shader SMAA Pass 3: 8x8 neighborhood blend with zero-cost fast path for flat pixels.
[shader("compute")]
[numthreads(8, 8, 1)]
void csMain(uint3 DTid : SV_DispatchThreadID) {
    SmaaArgs* args = (SmaaArgs*)gPushPtr;
    if (DTid.x >= args->width || DTid.y >= args->height) {
        return;
    }
    Texture2D colorTex = heapTex2D(args->colorTexIdx);
    Texture2D blendTex = heapTex2D(args->blendTexIdx);
    RWTexture2D<float4> dstOut = heapRWFloat4(args->dstUavIdx);

    float2 uv = (float2(DTid.xy) + 0.5) * args->rtMetrics.xy;
    dstOut[DTid.xy] = smaaNeighborhoodBlendCore(
        colorTex,
        blendTex,
        heapSampler(args->linearSamplerIdx),
        heapSampler(args->pointSamplerIdx),
        args->rtMetrics,
        uv
    );
}
