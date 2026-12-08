import common;

// Fullscreen HDR Bloom composite + selectable modern tonemapper (gated via --hdr / --tonemap / UER_HDR).
// Modes: 1 = AgX (default for --hdr), 2 = ACES Filmic, 3 = Khronos PBR Neutral, 4 = Extended Reinhard.
struct HdrTonemapArgs {
    float4 params; // x = exposureMul (exp2(ev)), y = bloomStrength, z = saturation, w = unused
    uint32_t hdrTexIdx;
    uint32_t bloomTexIdx;
    uint32_t samplerIdx;
    uint32_t mode;
};

[shader("vertex")]
FullscreenVSOut vsMain(uint vid : SV_VertexID) { return fullscreenTriVS(vid); }

// Exact IEC 61966-2-1 sRGB <-> linear transfer (preserves deep shadow toe vs pow(2.2) crush!).
float3 srgbToLinear(float3 c) {
    float3 x = max(c, 0.0);
    float3 lo = x * (1.0 / 12.92);
    float3 hi = pow((x + 0.055) * (1.0 / 1.055), float3(2.4, 2.4, 2.4));
    return float3(x.x <= 0.04045 ? lo.x : hi.x, x.y <= 0.04045 ? lo.y : hi.y, x.z <= 0.04045 ? lo.z : hi.z);
}

float3 linearToSrgb(float3 c) {
    float3 x = max(c, 0.0);
    float3 lo = x * 12.92;
    float3 hi = 1.055 * pow(x, float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return float3(x.x <= 0.0031308 ? lo.x : hi.x, x.y <= 0.0031308 ? lo.y : hi.y, x.z <= 0.0031308 ? lo.z : hi.z);
}

// Troy Sobotka / Blender 4 AgX tonemapper (inset + 6th-order sigmoid + outset, shadow-toe preserved).
float3 agxDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

float3 tonemapAgx(float3 lin, float3 sdrRef) {
    const float3x3 agxMat = float3x3(
        0.842479062253094, 0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772, 0.0791661274605434,
        0.0423756549057051, 0.0784336,          0.879142973793104
    );
    const float3x3 agxMatInv = float3x3(
         1.19687900512017,   -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562,  1.15190312990417,   -0.0989611768448433,
        -0.0529716355144438, -0.0980434501171241,  1.15107367264116
    );
    const float minEv = -12.47393;
    const float maxEv = 4.026069;

    float3 v = mul(agxMat, max(lin * 1.25, 1e-6));
    v = clamp(log2(v), minEv, maxEv);
    v = (v - minEv) / (maxEv - minEv);
    v = agxDefaultContrastApprox(v);
    v = saturate(mul(agxMatInv, v));
    // Preserve deep shadow legibility in dark horror corridors where AgX's filmic toe dips below input.
    float3 t = smoothstep(float3(0.0, 0.0, 0.0), float3(0.24, 0.24, 0.24), sdrRef);
    v = lerp(sdrRef, v, t);
    float luma = dot(v, float3(0.2126, 0.7152, 0.0722));
    v = lerp(float3(luma, luma, luma), v, 1.12);
    return saturate(v);
}

// Fitted ACES Filmic (Narkowicz) with shadow-toe preservation.
float3 tonemapAces(float3 lin, float3 sdrRef) {
    float3 x = lin * 1.25;
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    float3 mapped = linearToSrgb(saturate((x * (a * x + b)) / (x * (c * x + d) + e)));
    float3 t = smoothstep(float3(0.0, 0.0, 0.0), float3(0.24, 0.24, 0.24), sdrRef);
    return saturate(lerp(sdrRef, mapped, t));
}

// Khronos PBR Neutral (exact hue preservation + smooth highlight rolloff, without dark-floor black crush).
float3 tonemapPbrNeutral(float3 color) {
    color *= 1.12;
    const float startCompression = 0.76;
    const float desaturation = 0.15;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) {
        return linearToSrgb(saturate(color));
    }
    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return linearToSrgb(saturate(lerp(color, float3(newPeak, newPeak, newPeak), g)));
}

// Extended luminance-preserving Reinhard.
float3 tonemapReinhard(float3 color) {
    const float whiteSq = 9.0; // white point = 3.0
    float l = dot(color, float3(0.2126, 0.7152, 0.0722));
    float lNew = (l * (1.0 + l / whiteSq)) / (1.0 + l);
    return linearToSrgb(saturate(color * (lNew / max(l, 1e-5))));
}

[shader("fragment")]
float4 fsMain(FullscreenVSOut input) : SV_Target {
    HdrTonemapArgs* args = (HdrTonemapArgs*)gPushPtr;
    SamplerState smp = heapSampler(args->samplerIdx);

    float3 hdr = max(heapTex2D(args->hdrTexIdx).SampleLevel(smp, input.uv, 0.0).rgb, 0.0);
    float3 bloom = max(heapTex2D(args->bloomTexIdx).SampleLevel(smp, input.uv, 0.0).rgb, 0.0);

    float3 combined = (hdr + bloom * args->params.y) * args->params.x;
    float3 lin = srgbToLinear(combined);

    float3 mapped;
    if (args->mode == 2u) {
        mapped = tonemapAces(lin, combined);
    } else if (args->mode == 3u) {
        mapped = tonemapPbrNeutral(lin);
    } else if (args->mode == 4u) {
        mapped = tonemapReinhard(lin);
    } else {
        mapped = tonemapAgx(lin, combined);
    }

    float luma = dot(mapped, float3(0.299, 0.587, 0.114));
    mapped = saturate(lerp(float3(luma, luma, luma), mapped, args->params.z));
    return float4(ignDither(mapped, input.pos.xy), 1.0);
}
