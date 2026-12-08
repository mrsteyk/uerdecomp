import aa_common;

// Faithful NVIDIA FXAA 3.11 PC Quality Preset 29 (ported from Fxaa3_11.h).
[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) {
    return makeFullscreenTri(vid);
}

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    FxaaPsArgs* args = (FxaaPsArgs*)gPushPtr;
    Texture2D tex = heapTex2D(args->srcTexIdx);
    SamplerState smp = heapSampler(args->linearSamplerIdx);

    float2 rcpFrame = args->rcpFrame.xy;
    float2 posM = input.uv;
    float4 rgbyM = tex.SampleLevel(smp, posM, 0.0);
    float lumaM = rgbLuma(rgbyM.rgb);

    float lumaS = rgbLuma(tex.SampleLevel(smp, posM + float2( 0.0,  1.0) * rcpFrame, 0.0).rgb);
    float lumaE = rgbLuma(tex.SampleLevel(smp, posM + float2( 1.0,  0.0) * rcpFrame, 0.0).rgb);
    float lumaN = rgbLuma(tex.SampleLevel(smp, posM + float2( 0.0, -1.0) * rcpFrame, 0.0).rgb);
    float lumaW = rgbLuma(tex.SampleLevel(smp, posM + float2(-1.0,  0.0) * rcpFrame, 0.0).rgb);

    float maxSM = max(lumaS, lumaM);
    float minSM = min(lumaS, lumaM);
    float maxESM = max(lumaE, maxSM);
    float minESM = min(lumaE, minSM);
    float maxWN = max(lumaN, lumaW);
    float minWN = min(lumaN, lumaW);
    float rangeMax = max(maxWN, maxESM);
    float rangeMin = min(minWN, minESM);
    float rangeMaxScaled = rangeMax * args->params.y;
    float range = rangeMax - rangeMin;
    float rangeMaxClamped = max(args->params.z, rangeMaxScaled);
    if (range < rangeMaxClamped) {
        return rgbyM;
    }

    float lumaNW = rgbLuma(tex.SampleLevel(smp, posM + float2(-1.0, -1.0) * rcpFrame, 0.0).rgb);
    float lumaSE = rgbLuma(tex.SampleLevel(smp, posM + float2( 1.0,  1.0) * rcpFrame, 0.0).rgb);
    float lumaNE = rgbLuma(tex.SampleLevel(smp, posM + float2( 1.0, -1.0) * rcpFrame, 0.0).rgb);
    float lumaSW = rgbLuma(tex.SampleLevel(smp, posM + float2(-1.0,  1.0) * rcpFrame, 0.0).rgb);

    float lumaNS = lumaN + lumaS;
    float lumaWE = lumaW + lumaE;
    float subpixRcpRange = 1.0 / range;
    float subpixNSWE = lumaNS + lumaWE;
    float edgeHorz1 = (-2.0 * lumaM) + lumaNS;
    float edgeVert1 = (-2.0 * lumaM) + lumaWE;

    float lumaNESE = lumaNE + lumaSE;
    float lumaNWNE = lumaNW + lumaNE;
    float edgeHorz2 = (-2.0 * lumaE) + lumaNESE;
    float edgeVert2 = (-2.0 * lumaN) + lumaNWNE;

    float lumaNWSW = lumaNW + lumaSW;
    float lumaSWSE = lumaSW + lumaSE;
    float edgeHorz4 = (abs(edgeHorz1) * 2.0) + abs(edgeHorz2);
    float edgeVert4 = (abs(edgeVert1) * 2.0) + abs(edgeVert2);
    float edgeHorz3 = (-2.0 * lumaW) + lumaNWSW;
    float edgeVert3 = (-2.0 * lumaS) + lumaSWSE;
    float edgeHorz = abs(edgeHorz3) + edgeHorz4;
    float edgeVert = abs(edgeVert3) + edgeVert4;

    float subpixNWSWNESE = lumaNWSW + lumaNESE;
    float lengthSign = rcpFrame.x;
    bool horzSpan = edgeHorz >= edgeVert;
    float subpixA = subpixNSWE * 2.0 + subpixNWSWNESE;

    if (!horzSpan) lumaN = lumaW;
    if (!horzSpan) lumaS = lumaE;
    if (horzSpan) lengthSign = rcpFrame.y;
    float subpixB = (subpixA * (1.0 / 12.0)) - lumaM;

    float gradientN = lumaN - lumaM;
    float gradientS = lumaS - lumaM;
    float lumaNN = lumaN + lumaM;
    float lumaSS = lumaS + lumaM;
    bool pairN = abs(gradientN) >= abs(gradientS);
    float gradient = max(abs(gradientN), abs(gradientS));
    if (pairN) lengthSign = -lengthSign;
    float subpixC = saturate(abs(subpixB) * subpixRcpRange);

    float2 posB = posM;
    float2 offNP;
    offNP.x = (!horzSpan) ? 0.0 : rcpFrame.x;
    offNP.y = ( horzSpan) ? 0.0 : rcpFrame.y;
    if (!horzSpan) posB.x += lengthSign * 0.5;
    if ( horzSpan) posB.y += lengthSign * 0.5;

    float2 posN = posB - offNP;
    float2 posP = posB + offNP;
    float subpixD = ((-2.0) * subpixC) + 3.0;
    float lumaEndN = rgbLuma(tex.SampleLevel(smp, posN, 0.0).rgb);
    float subpixE = subpixC * subpixC;
    float lumaEndP = rgbLuma(tex.SampleLevel(smp, posP, 0.0).rgb);

    if (!pairN) lumaNN = lumaSS;
    float gradientScaled = gradient * 0.25;
    float lumaMM = lumaM - lumaNN * 0.5;
    float subpixF = subpixD * subpixE;
    bool lumaMLTZero = lumaMM < 0.0;

    lumaEndN -= lumaNN * 0.5;
    lumaEndP -= lumaNN * 0.5;
    bool doneN = abs(lumaEndN) >= gradientScaled;
    bool doneP = abs(lumaEndP) >= gradientScaled;
    if (!doneN) posN -= offNP * 1.5;
    bool doneNP = (!doneN) || (!doneP);
    if (!doneP) posP += offNP * 1.5;

    // Preset 29: 11 remaining step sizes [1.5, 2, 2, 2, 2, 2, 2, 2, 2, 4, 8]
    static const float steps[11] = { 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0, 8.0 };
    [unroll] for (int i = 0; i < 10; ++i) {
        if (!doneNP) break;
        if (!doneN) lumaEndN = rgbLuma(tex.SampleLevel(smp, posN, 0.0).rgb) - lumaNN * 0.5;
        if (!doneP) lumaEndP = rgbLuma(tex.SampleLevel(smp, posP, 0.0).rgb) - lumaNN * 0.5;
        doneN = abs(lumaEndN) >= gradientScaled;
        doneP = abs(lumaEndP) >= gradientScaled;
        if (!doneN) posN -= offNP * steps[i];
        doneNP = (!doneN) || (!doneP);
        if (!doneP) posP += offNP * steps[i];
    }

    float dstN = horzSpan ? (posM.x - posN.x) : (posM.y - posN.y);
    float dstP = horzSpan ? (posP.x - posM.x) : (posP.y - posM.y);
    bool goodSpanN = (lumaEndN < 0.0) != lumaMLTZero;
    float spanLength = dstP + dstN;
    bool goodSpanP = (lumaEndP < 0.0) != lumaMLTZero;
    float spanLengthRcp = 1.0 / max(spanLength, 1e-6);

    bool directionN = dstN < dstP;
    float dst = min(dstN, dstP);
    bool goodSpan = directionN ? goodSpanN : goodSpanP;
    float subpixG = subpixF * subpixF;
    float pixelOffset = (dst * (-spanLengthRcp)) + 0.5;
    float subpixH = subpixG * args->params.x;

    float pixelOffsetGood = goodSpan ? pixelOffset : 0.0;
    float pixelOffsetSubpix = max(pixelOffsetGood, subpixH);
    if (!horzSpan) posM.x += pixelOffsetSubpix * lengthSign;
    if ( horzSpan) posM.y += pixelOffsetSubpix * lengthSign;
    return float4(tex.SampleLevel(smp, posM, 0.0).rgb, rgbyM.a);
}
