// Shared Jorge Jimenez SMAA 1x High core (ported directly from ../../smaa/SMAA.hlsl).
// Used by both original Fragment-Shader SMAA (smaa_ps_*) and Compute-Shader SMAA (smaa_cs_*).

static const float SMAA_THRESHOLD = 0.1;
static const int SMAA_MAX_SEARCH_STEPS = 16;
static const int SMAA_MAX_SEARCH_STEPS_DIAG = 8;
static const float SMAA_CORNER_ROUNDING_NORM = 0.25;
static const float SMAA_LOCAL_CONTRAST_ADAPTATION_FACTOR = 2.0;
static const float SMAA_AREATEX_MAX_DISTANCE = 16.0;
static const float SMAA_AREATEX_MAX_DISTANCE_DIAG = 20.0;
static const float2 SMAA_AREATEX_PIXEL_SIZE = float2(1.0 / 160.0, 1.0 / 560.0);
static const float SMAA_AREATEX_SUBTEX_SIZE = 1.0 / 7.0;
static const float2 SMAA_SEARCHTEX_SIZE = float2(66.0, 33.0);
static const float2 SMAA_SEARCHTEX_PACKED_SIZE = float2(64.0, 16.0);

float2 smaaDecodeDiagBilinear2(float2 e) {
    e.r = e.r * abs(5.0 * e.r - 5.0 * 0.75);
    return round(e);
}

float4 smaaDecodeDiagBilinear4(float4 e) {
    e.rb = e.rb * abs(5.0 * e.rb - 5.0 * 0.75);
    return round(e);
}

float2 smaaSearchDiag1(Texture2D edgesTex, SamplerState smpLin, float4 rtMetrics, float2 texcoord, float2 dir, out float2 e) {
    float4 coord = float4(texcoord, -1.0, 1.0);
    float3 t = float3(rtMetrics.xy, 1.0);
    e = float2(0.0, 0.0);
    while (coord.z < float(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9) {
        coord.xyz = t * float3(dir, 1.0) + coord.xyz;
        e = edgesTex.SampleLevel(smpLin, coord.xy, 0.0).rg;
        coord.w = dot(e, float2(0.5, 0.5));
    }
    return coord.zw;
}

float2 smaaSearchDiag2(Texture2D edgesTex, SamplerState smpLin, float4 rtMetrics, float2 texcoord, float2 dir, out float2 e) {
    float4 coord = float4(texcoord, -1.0, 1.0);
    coord.x += 0.25 * rtMetrics.x;
    float3 t = float3(rtMetrics.xy, 1.0);
    e = float2(0.0, 0.0);
    while (coord.z < float(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9) {
        coord.xyz = t * float3(dir, 1.0) + coord.xyz;
        e = smaaDecodeDiagBilinear2(edgesTex.SampleLevel(smpLin, coord.xy, 0.0).rg);
        coord.w = dot(e, float2(0.5, 0.5));
    }
    return coord.zw;
}

float2 smaaAreaDiag(Texture2D areaTex, SamplerState smpLin, float2 dist, float2 e) {
    float2 tc = float2(SMAA_AREATEX_MAX_DISTANCE_DIAG, SMAA_AREATEX_MAX_DISTANCE_DIAG) * e + dist;
    tc = SMAA_AREATEX_PIXEL_SIZE * tc + 0.5 * SMAA_AREATEX_PIXEL_SIZE;
    tc.x += 0.5;
    return areaTex.SampleLevel(smpLin, tc, 0.0).rg;
}

float2 smaaCalcDiagWeights(Texture2D edgesTex, Texture2D areaTex, SamplerState smpLin, float4 rtMetrics, float2 texcoord, float2 e) {
    float2 weights = float2(0.0, 0.0);
    float4 d;
    float2 end;
    if (e.r > 0.0) {
        d.xz = smaaSearchDiag1(edgesTex, smpLin, rtMetrics, texcoord, float2(-1.0, 1.0), end);
        d.x += float(end.y > 0.9);
    } else {
        d.xz = float2(0.0, 0.0);
    }
    d.yw = smaaSearchDiag1(edgesTex, smpLin, rtMetrics, texcoord, float2(1.0, -1.0), end);

    if (d.x + d.y > 2.0) {
        float4 coords = float4(-d.x + 0.25, d.x, d.y, -d.y - 0.25) * rtMetrics.xyxy + texcoord.xyxy;
        float4 c;
        c.xy = edgesTex.SampleLevel(smpLin, coords.xy + float2(-1.0, 0.0) * rtMetrics.xy, 0.0).rg;
        c.zw = edgesTex.SampleLevel(smpLin, coords.zw + float2( 1.0, 0.0) * rtMetrics.xy, 0.0).rg;
        c.yxwz = smaaDecodeDiagBilinear4(c.xyzw);
        float2 cc = float2(2.0, 2.0) * c.xz + c.yw;
        if (d.z < 0.9) cc.x = 0.0;
        if (d.w < 0.9) cc.y = 0.0;
        weights += smaaAreaDiag(areaTex, smpLin, d.xy, cc);
    }

    d.xz = smaaSearchDiag2(edgesTex, smpLin, rtMetrics, texcoord, float2(-1.0, -1.0), end);
    if (edgesTex.SampleLevel(smpLin, texcoord + float2(1.0, 0.0) * rtMetrics.xy, 0.0).r > 0.0) {
        d.yw = smaaSearchDiag2(edgesTex, smpLin, rtMetrics, texcoord, float2(1.0, 1.0), end);
        d.y += float(end.y > 0.9);
    } else {
        d.yw = float2(0.0, 0.0);
    }

    if (d.x + d.y > 2.0) {
        float4 coords = float4(-d.x, -d.x, d.y, d.y) * rtMetrics.xyxy + texcoord.xyxy;
        float4 c;
        c.x  = edgesTex.SampleLevel(smpLin, coords.xy + float2(-1.0,  0.0) * rtMetrics.xy, 0.0).g;
        c.y  = edgesTex.SampleLevel(smpLin, coords.xy + float2( 0.0, -1.0) * rtMetrics.xy, 0.0).r;
        c.zw = edgesTex.SampleLevel(smpLin, coords.zw + float2( 1.0,  0.0) * rtMetrics.xy, 0.0).gr;
        float2 cc = float2(2.0, 2.0) * c.xz + c.yw;
        if (d.z < 0.9) cc.x = 0.0;
        if (d.w < 0.9) cc.y = 0.0;
        weights += smaaAreaDiag(areaTex, smpLin, d.xy, cc).gr;
    }
    return weights;
}

float smaaSearchLength(Texture2D searchTex, SamplerState smpPoint, float2 e, float offset) {
    float2 scale = SMAA_SEARCHTEX_SIZE * float2(0.5, -1.0) + float2(-1.0, 1.0);
    float2 bias  = SMAA_SEARCHTEX_SIZE * float2(offset, 1.0) + float2(0.5, -0.5);
    scale /= SMAA_SEARCHTEX_PACKED_SIZE;
    bias  /= SMAA_SEARCHTEX_PACKED_SIZE;
    return searchTex.SampleLevel(smpPoint, scale * e + bias, 0.0).r;
}

float smaaSearchXLeft(Texture2D edgesTex, Texture2D searchTex, SamplerState smpLin, SamplerState smpPoint, float4 rtMetrics, float2 texcoord, float end) {
    float2 e = float2(0.0, 1.0);
    while (texcoord.x > end && e.g > 0.8281 && e.r == 0.0) {
        e = edgesTex.SampleLevel(smpLin, texcoord, 0.0).rg;
        texcoord = float2(-2.0, 0.0) * rtMetrics.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaaSearchLength(searchTex, smpPoint, e, 0.0) + 3.25;
    return rtMetrics.x * offset + texcoord.x;
}

float smaaSearchXRight(Texture2D edgesTex, Texture2D searchTex, SamplerState smpLin, SamplerState smpPoint, float4 rtMetrics, float2 texcoord, float end) {
    float2 e = float2(0.0, 1.0);
    while (texcoord.x < end && e.g > 0.8281 && e.r == 0.0) {
        e = edgesTex.SampleLevel(smpLin, texcoord, 0.0).rg;
        texcoord = float2(2.0, 0.0) * rtMetrics.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaaSearchLength(searchTex, smpPoint, e, 0.5) + 3.25;
    return -rtMetrics.x * offset + texcoord.x;
}

float smaaSearchYUp(Texture2D edgesTex, Texture2D searchTex, SamplerState smpLin, SamplerState smpPoint, float4 rtMetrics, float2 texcoord, float end) {
    float2 e = float2(1.0, 0.0);
    while (texcoord.y > end && e.r > 0.8281 && e.g == 0.0) {
        e = edgesTex.SampleLevel(smpLin, texcoord, 0.0).rg;
        texcoord = float2(0.0, -2.0) * rtMetrics.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaaSearchLength(searchTex, smpPoint, e.gr, 0.0) + 3.25;
    return rtMetrics.y * offset + texcoord.y;
}

float smaaSearchYDown(Texture2D edgesTex, Texture2D searchTex, SamplerState smpLin, SamplerState smpPoint, float4 rtMetrics, float2 texcoord, float end) {
    float2 e = float2(1.0, 0.0);
    while (texcoord.y < end && e.r > 0.8281 && e.g == 0.0) {
        e = edgesTex.SampleLevel(smpLin, texcoord, 0.0).rg;
        texcoord = float2(0.0, 2.0) * rtMetrics.xy + texcoord;
    }
    float offset = -(255.0 / 127.0) * smaaSearchLength(searchTex, smpPoint, e.gr, 0.5) + 3.25;
    return -rtMetrics.y * offset + texcoord.y;
}

float2 smaaArea(Texture2D areaTex, SamplerState smpLin, float2 dist, float e1, float e2) {
    float2 tc = float2(SMAA_AREATEX_MAX_DISTANCE, SMAA_AREATEX_MAX_DISTANCE) * round(4.0 * float2(e1, e2)) + dist;
    tc = SMAA_AREATEX_PIXEL_SIZE * tc + 0.5 * SMAA_AREATEX_PIXEL_SIZE;
    return areaTex.SampleLevel(smpLin, tc, 0.0).rg;
}

void smaaDetectHorzCorner(Texture2D edgesTex, SamplerState smpLin, float4 rtMetrics, inout float2 weights, float4 texcoord, float2 d) {
    float2 leftRight = step(d.xy, d.yx);
    float2 rounding = (1.0 - SMAA_CORNER_ROUNDING_NORM) * leftRight / max(leftRight.x + leftRight.y, 1e-5);
    float2 factor = float2(1.0, 1.0);
    factor.x -= rounding.x * edgesTex.SampleLevel(smpLin, texcoord.xy + float2(0.0,  1.0) * rtMetrics.xy, 0.0).r;
    factor.x -= rounding.y * edgesTex.SampleLevel(smpLin, texcoord.zw + float2(1.0,  1.0) * rtMetrics.xy, 0.0).r;
    factor.y -= rounding.x * edgesTex.SampleLevel(smpLin, texcoord.xy + float2(0.0, -2.0) * rtMetrics.xy, 0.0).r;
    factor.y -= rounding.y * edgesTex.SampleLevel(smpLin, texcoord.zw + float2(1.0, -2.0) * rtMetrics.xy, 0.0).r;
    weights *= saturate(factor);
}

void smaaDetectVertCorner(Texture2D edgesTex, SamplerState smpLin, float4 rtMetrics, inout float2 weights, float4 texcoord, float2 d) {
    float2 leftRight = step(d.xy, d.yx);
    float2 rounding = (1.0 - SMAA_CORNER_ROUNDING_NORM) * leftRight / max(leftRight.x + leftRight.y, 1e-5);
    float2 factor = float2(1.0, 1.0);
    factor.x -= rounding.x * edgesTex.SampleLevel(smpLin, texcoord.xy + float2( 1.0, 0.0) * rtMetrics.xy, 0.0).g;
    factor.x -= rounding.y * edgesTex.SampleLevel(smpLin, texcoord.zw + float2( 1.0, 1.0) * rtMetrics.xy, 0.0).g;
    factor.y -= rounding.x * edgesTex.SampleLevel(smpLin, texcoord.xy + float2(-2.0, 0.0) * rtMetrics.xy, 0.0).g;
    factor.y -= rounding.y * edgesTex.SampleLevel(smpLin, texcoord.zw + float2(-2.0, 1.0) * rtMetrics.xy, 0.0).g;
    weights *= saturate(factor);
}

float4 smaaCalcWeightsCore(
    Texture2D edgesTex,
    Texture2D areaTex,
    Texture2D searchTex,
    SamplerState smpLin,
    SamplerState smpPoint,
    float4 rtMetrics,
    float2 texcoord
) {
    float2 e = edgesTex.SampleLevel(smpPoint, texcoord, 0.0).rg;
    float4 weights = float4(0.0, 0.0, 0.0, 0.0);
    if (e.r == 0.0 && e.g == 0.0) {
        return weights;
    }

    float2 pixcoord = texcoord * rtMetrics.zw;
    float4 off0 = rtMetrics.xyxy * float4(-0.25, -0.125,  1.25, -0.125) + texcoord.xyxy;
    float4 off1 = rtMetrics.xyxy * float4(-0.125, -0.25, -0.125,  1.25) + texcoord.xyxy;
    float4 off2 = rtMetrics.xxyy * (float4(-2.0, 2.0, -2.0, 2.0) * float(SMAA_MAX_SEARCH_STEPS))
                + float4(off0.xz, off1.yw);

    if (e.g > 0.0) {
        weights.rg = smaaCalcDiagWeights(edgesTex, areaTex, smpLin, rtMetrics, texcoord, e);
        if (weights.r == -weights.g) {
            float3 coords;
            coords.x = smaaSearchXLeft(edgesTex, searchTex, smpLin, smpPoint, rtMetrics, off0.xy, off2.x);
            coords.y = off1.y;
            float e1 = edgesTex.SampleLevel(smpLin, coords.xy, 0.0).r;
            coords.z = smaaSearchXRight(edgesTex, searchTex, smpLin, smpPoint, rtMetrics, off0.zw, off2.y);
            float2 d = abs(round(rtMetrics.zz * coords.xz - pixcoord.xx));
            float e2 = edgesTex.SampleLevel(smpLin, coords.zy + float2(1.0, 0.0) * rtMetrics.xy, 0.0).r;
            weights.rg = smaaArea(areaTex, smpLin, sqrt(d), e1, e2);
            coords.y = texcoord.y;
            smaaDetectHorzCorner(edgesTex, smpLin, rtMetrics, weights.rg, coords.xyzy, d);
        } else {
            e.r = 0.0;
        }
    }

    if (e.r > 0.0) {
        float3 coords;
        coords.y = smaaSearchYUp(edgesTex, searchTex, smpLin, smpPoint, rtMetrics, off1.xy, off2.z);
        coords.x = off0.x;
        float e1 = edgesTex.SampleLevel(smpLin, coords.xy, 0.0).g;
        coords.z = smaaSearchYDown(edgesTex, searchTex, smpLin, smpPoint, rtMetrics, off1.zw, off2.w);
        float2 d = abs(round(rtMetrics.ww * coords.yz - pixcoord.yy));
        float e2 = edgesTex.SampleLevel(smpLin, coords.xz + float2(0.0, 1.0) * rtMetrics.xy, 0.0).g;
        weights.ba = smaaArea(areaTex, smpLin, sqrt(d), e1, e2);
        coords.x = texcoord.x;
        smaaDetectVertCorner(edgesTex, smpLin, rtMetrics, weights.ba, coords.xyxz, d);
    }
    return weights;
}

float4 smaaNeighborhoodBlendCore(
    Texture2D colorTex,
    Texture2D blendTex,
    SamplerState smpLin,
    SamplerState smpPoint,
    float4 rtMetrics,
    float2 texcoord
) {
    float4 a;
    a.x = blendTex.SampleLevel(smpPoint, texcoord + float2(1.0, 0.0) * rtMetrics.xy, 0.0).a;
    a.y = blendTex.SampleLevel(smpPoint, texcoord + float2(0.0, 1.0) * rtMetrics.xy, 0.0).g;
    a.wz = blendTex.SampleLevel(smpPoint, texcoord, 0.0).xz;

    if (dot(a, float4(1.0, 1.0, 1.0, 1.0)) < 1e-5) {
        return colorTex.SampleLevel(smpLin, texcoord, 0.0);
    }

    bool h = max(a.x, a.z) > max(a.y, a.w);
    float4 blendingOffset = float4(0.0, a.y, 0.0, a.w);
    float2 blendingWeight = a.yw;
    if (h) {
        blendingOffset = float4(a.x, 0.0, a.z, 0.0);
        blendingWeight = a.xz;
    }
    blendingWeight /= max(dot(blendingWeight, float2(1.0, 1.0)), 1e-5);

    float4 blendingCoord = blendingOffset * float4(rtMetrics.xy, -rtMetrics.xy) + texcoord.xyxy;
    float4 color = blendingWeight.x * colorTex.SampleLevel(smpLin, blendingCoord.xy, 0.0);
    color += blendingWeight.y * colorTex.SampleLevel(smpLin, blendingCoord.zw, 0.0);
    return color;
}
