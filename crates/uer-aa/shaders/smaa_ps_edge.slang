import aa_common;
import smaa_core;

[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) {
    return makeFullscreenTri(vid);
}

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    SmaaArgs* args = (SmaaArgs*)gPushPtr;
    Texture2D colorTex = heapTex2D(args->colorTexIdx);
    SamplerState smp = heapSampler(args->pointSamplerIdx);
    float2 rcp = args->rtMetrics.xy;
    float2 uv = input.uv;

    static const float3 W = float3(0.2126, 0.7152, 0.0722);
    float L = dot(colorTex.SampleLevel(smp, uv, 0.0).rgb, W);
    float Lleft = dot(colorTex.SampleLevel(smp, uv + float2(-1.0, 0.0) * rcp, 0.0).rgb, W);
    float Ltop  = dot(colorTex.SampleLevel(smp, uv + float2( 0.0,-1.0) * rcp, 0.0).rgb, W);

    float4 delta;
    delta.xy = abs(L - float2(Lleft, Ltop));
    float2 edges = step(float2(SMAA_THRESHOLD, SMAA_THRESHOLD), delta.xy);
    if (dot(edges, float2(1.0, 1.0)) == 0.0) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float Lright  = dot(colorTex.SampleLevel(smp, uv + float2( 1.0, 0.0) * rcp, 0.0).rgb, W);
    float Lbottom = dot(colorTex.SampleLevel(smp, uv + float2( 0.0, 1.0) * rcp, 0.0).rgb, W);
    delta.zw = abs(L - float2(Lright, Lbottom));
    float2 maxDelta = max(delta.xy, delta.zw);

    float Lll = dot(colorTex.SampleLevel(smp, uv + float2(-2.0, 0.0) * rcp, 0.0).rgb, W);
    float Ltt = dot(colorTex.SampleLevel(smp, uv + float2( 0.0,-2.0) * rcp, 0.0).rgb, W);
    delta.zw = abs(float2(Lleft, Ltop) - float2(Lll, Ltt));
    maxDelta = max(maxDelta, delta.zw);
    float finalDelta = max(maxDelta.x, maxDelta.y);
    edges *= step(finalDelta, SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR * delta.xy);
    return float4(edges, 0.0, 0.0);
}
