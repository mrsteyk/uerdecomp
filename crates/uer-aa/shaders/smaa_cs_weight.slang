import aa_common;
import smaa_core;

// Compute-Shader SMAA Pass 2: barrier-free warp-coherent early-out skips AreaTex/SearchTex on flat pixels!
[shader("compute")]
[numthreads(8, 8, 1)]
void csMain(uint3 DTid : SV_DispatchThreadID) {
    SmaaArgs* args = (SmaaArgs*)gPushPtr;
    if (DTid.x >= args->width || DTid.y >= args->height) {
        return;
    }
    Texture2D edgesTex = heapTex2D(args->edgesTexIdx);
    RWTexture2D<float4> blendOut = heapRWFloat4(args->dstUavIdx);
    float2 e = edgesTex.Load(int3(int2(DTid.xy), 0)).rg;
    if (e.r == 0.0 && e.g == 0.0) {
        blendOut[DTid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float2 uv = (float2(DTid.xy) + 0.5) * args->rtMetrics.xy;
    float4 w = smaaCalcWeightsCore(
        edgesTex,
        heapTex2D(args->areaTexIdx),
        heapTex2D(args->searchTexIdx),
        heapSampler(args->linearSamplerIdx),
        heapSampler(args->pointSamplerIdx),
        args->rtMetrics,
        uv
    );
    blendOut[DTid.xy] = w;
}
