import aa_common;
import smaa_core;

[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) {
    return makeFullscreenTri(vid);
}

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    SmaaArgs* args = (SmaaArgs*)gPushPtr;
    return smaaCalcWeightsCore(
        heapTex2D(args->edgesTexIdx),
        heapTex2D(args->areaTexIdx),
        heapTex2D(args->searchTexIdx),
        heapSampler(args->linearSamplerIdx),
        heapSampler(args->pointSamplerIdx),
        args->rtMetrics,
        input.uv
    );
}
