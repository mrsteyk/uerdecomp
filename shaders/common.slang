// Shared Slang helpers for Vulkan 1.4 + VK_EXT_descriptor_heap + untyped GPU pointers.
// Push data carries ONLY a 64-bit GPU device address pointing into the per-frame scratch buffer.

[[vk::push_constant]]
uint64_t gPushPtr;

Texture2D heapTex2D(uint32_t idx) {
    return DescriptorHandle<Texture2D>(uint2(idx, 0));
}

Texture2DMS<float> heapTex2DMS(uint32_t idx) {
    return DescriptorHandle<Texture2DMS<float>>(uint2(idx, 0));
}

Texture2DMS<float4> heapTex2DMS4(uint32_t idx) {
    return DescriptorHandle<Texture2DMS<float4>>(uint2(idx, 0));
}
TextureCube heapTexCube(uint32_t idx) {
    return DescriptorHandle<TextureCube>(uint2(idx, 0));
}

SamplerState heapSampler(uint32_t idx) {
    return DescriptorHandle<SamplerState>(uint2(idx, 0));
}

static const float PI = 3.14159265359;

float3 reconstructNormalBC5(float2 rg) {
    float2 xy = rg * 2.0 - 1.0;
    float z = sqrt(max(0.0, 1.0 - dot(xy, xy)));
    return float3(xy, z);
}

// 28-byte quantized GPU vertex (down from 72B uncompressed = 2.57x less vertex bandwidth!)
// Paired with meshopt vertex-cache/overdraw/fetch optimization + hardware indexed draw (PTVC).
struct PackedVertex3D {
    float3 pos;         // 12B exact f32 position
    uint32_t normalOct; //  4B octahedral SNORM16x2 (< 0.002 deg error)
    uint32_t tangOct;   //  4B octahedral SNORM16x2 (bit 0 = bitangent sign)
    uint32_t uv0Half;   //  4B IEEE-754 f16x2 UV0
    uint32_t colorRgba; //  4B UNORM8x4 RGBA vertex color
};

float2 octEncode(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z < 0.0) {
        float2 w = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = w;
    }
    return n.xy;
}

float3 octDecode(float2 f) {
    float3 n = float3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = saturate(-n.z);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

float3 unpackOctSnorm16(uint32_t p) {
    int ix = int(p << 16) >> 16;
    int iy = int(p) >> 16;
    return octDecode(clamp(float2(float(ix), float(iy)) / 32767.0, -1.0, 1.0));
}

float4 unpackTangentOct(uint32_t p) {
    float sign = ((p & 1u) != 0u) ? -1.0 : 1.0;
    int ix = int((p & 0xFFFEu) << 16) >> 16;
    int iy = int(p) >> 16;
    return float4(octDecode(clamp(float2(float(ix), float(iy)) / 32767.0, -1.0, 1.0)), sign);
}

float2 unpackHalf2(uint32_t p) {
    return float2(f16tof32(p & 0xFFFFu), f16tof32(p >> 16));
}

float4 unpackRgba8(uint32_t p) {
    return float4(float(p & 0xFFu), float((p >> 8) & 0xFFu), float((p >> 16) & 0xFFu), float(p >> 24)) * (1.0 / 255.0);
}

struct FullscreenVSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

FullscreenVSOut fullscreenTriVS(uint vid) {
    static const float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    FullscreenVSOut o;
    o.pos = float4(pos[vid], 0.0, 1.0);
    o.uv  = pos[vid] * 0.5 + 0.5;
    return o;
}

float3 ignDither(float3 c, float2 screenPos) {
    float ign = frac(52.9829189 * frac(dot(screenPos, float2(0.06711056, 0.00583715))));
    return saturate(c + (ign - 0.5) / 255.0);
}

// Shared 3D draw arguments (identical layout across G-Buffer, Transparent, Depth Prepass, Forward+)
// flags:
//   bit0  (1)    = diffuseTex
//   bit1  (2)    = normalMap (BC5)
//   bit2  (4)    = roughMetalMap
//   bit3  (8)    = emissiveMap
//   bit4  (16)   = fogEnabled
//   bit5  (32)   = fullbright
//   bit6  (64)   = emissiveMulColor
//   bit7  (128)  = envMap (IBL)
//   bit8  (256)  = fakeCurve
//   bit9  (512)  = additiveBlend (fog fades toward black instead of fogColor)
//   bit10 (1024) = specularAA (Tokuyoshi/Kaplanyan analytic roughness filter, non-temporal, HDR mode)
//   bit11 (2048) = multiplyBlend (fade toward white by alpha)
struct Draw3DArgs {
    float4x4 world;
    float4x4 viewProj;
    float4 entityColor;
    float4 ambientAndFogNear; // rgb = ambient, w = fogNear
    float4 fogColorAndFar;    // rgb = fogColor, w = fogFar
    float4 materialParams;    // x = roughness, y = metallic, z = emissiveMul, w = alpha
    float4 eyePosAndFlags;    // xyz = eyePos, w = unused
    uint64_t vertexBufPtr;
    uint64_t skinBufPtr;
    uint64_t boneMatsPtr;
    uint32_t diffuseTexIdx;
    uint32_t normalTexIdx;
    uint32_t materialTexIdx;
    uint32_t emissiveTexIdx;
    uint32_t samplerIdx;
    uint32_t flags;
    uint32_t envCubeIdx;
    uint32_t pad0;
};

struct DeferredLight {
    float4 posAndInvRange; // xyz = LightPos.xyz, w = LightPos.w (1 / range)
    float4 colorAndType;   // rgb = LightColor, w = 0:dir, 1:point, 2:spot
    float4 dirAndScatter;  // xyz = LightDirection, w = LightScattering
    float4x4 spotViewProj; // LightViewProj (Vulkan clip space)
    uint32_t spotTexIdx;   // Heap idx of SpotMap
    uint32_t rampTexIdx;   // Heap idx of RampMap
    uint32_t flags;        // bit0=hasSpotMap, bit1=hasRampMap, bit2=hasSpotMatrix
    uint32_t pad0;
};

struct TileLights {
    uint32_t count;
    uint32_t indices[63];
};
struct SkinnedVertex {
    float3 pos;
    float3 normal;
    float4 tangent;
};

float4x4 loadSkinMatrix(Draw3DArgs* args, uint vid, out bool hasSkin) {
    hasSkin = false;
    if (args->skinBufPtr != 0 && args->boneMatsPtr != 0) {
        uint2 sw = ((uint2*)args->skinBufPtr)[vid];
        float4 w = float4(
            float(sw.y & 0xFFu),
            float((sw.y >> 8) & 0xFFu),
            float((sw.y >> 16) & 0xFFu),
            float(sw.y >> 24)
        ) * (1.0 / 255.0);
        float wsum = w.x + w.y + w.z + w.w;
        if (wsum > 0.001) {
            w /= wsum;
            float4x4* bones = (float4x4*)args->boneMatsPtr;
            hasSkin = true;
            return bones[sw.x & 0xFFu] * w.x
                + bones[(sw.x >> 8) & 0xFFu] * w.y
                + bones[(sw.x >> 16) & 0xFFu] * w.z
                + bones[sw.x >> 24] * w.w;
        }
    }
    return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);
}

float3 loadSkinnedPos(Draw3DArgs* args, PackedVertex3D v, uint vid) {
    bool hasSkin;
    float4x4 skin = loadSkinMatrix(args, vid, hasSkin);
    return hasSkin ? mul(skin, float4(v.pos, 1.0)).xyz : v.pos;
}

SkinnedVertex loadSkinnedVertex(Draw3DArgs* args, PackedVertex3D v, uint vid) {
    SkinnedVertex sv;
    sv.pos = v.pos;
    sv.normal = unpackOctSnorm16(v.normalOct);
    sv.tangent = unpackTangentOct(v.tangOct);
    bool hasSkin;
    float4x4 skin = loadSkinMatrix(args, vid, hasSkin);
    if (hasSkin) {
        sv.pos = mul(skin, float4(sv.pos, 1.0)).xyz;
        sv.normal = normalize(mul((float3x3)skin, sv.normal));
        sv.tangent.xyz = normalize(mul((float3x3)skin, sv.tangent.xyz));
    }
    return sv;
}

float3 sampleWorldNormal(Draw3DArgs* args, SamplerState smp, float3 worldNorm, float4 tangent, float2 uv0) {
    float3 N = normalize(worldNorm);
    if ((args->flags & 2u) != 0u) {
        float3 tsN = reconstructNormalBC5(heapTex2D(args->normalTexIdx).Sample(smp, uv0).rg);
        float3 T = normalize(tangent.xyz);
        float3 B = cross(N, T) * tangent.w;
        N = normalize(T * tsN.x + B * tsN.y + N * tsN.z);
    }
    return N;
}

float2 sampleRoughMetal(Draw3DArgs* args, SamplerState smp, float2 uv0, float3 N, bool specAA) {
    float rough = args->materialParams.x;
    float metal = args->materialParams.y;
    if ((args->flags & 4u) != 0u) {
        float4 rm = heapTex2D(args->materialTexIdx).Sample(smp, uv0);
        rough += rm.r;
        metal += rm.g;
    }
    rough = clamp(rough * rough, 0.004, 1.0);
    metal = clamp(metal, 0.03, 0.95);
    if (specAA) {
        rough = filterRoughnessSpecularAA(rough, N);
    }
    return float2(rough, metal);
}

// Tokuyoshi & Kaplanyan (2021) analytic screen-space specular anti-aliasing (non-temporal, NO TAA).
// Computes pixel-footprint shading-normal variance via ddx/ddy, capturing both sharp geometric edges
// and high-frequency normal-map shimmering, and widens the microfacet roughness lobe analytically.
float filterRoughnessSpecularAA(float rough, float3 N) {
    float3 dndu = ddx(N);
    float3 dndv = ddy(N);
    float variance = 0.25 * (dot(dndu, dndu) + dot(dndv, dndv));
    float kernelRoughness2 = min(2.0 * variance, 0.22);
    return sqrt(clamp(rough * rough + kernelRoughness2, 0.004 * 0.004, 1.0));
}

// Exact UER PBR.fx + Input.fx helpers
float3 uerSpecularDominantDir(float3 normal, float3 reflection, float roughness) {
    float smoothness = 1.0 - roughness;
    float lerpFactor = smoothness * (sqrt(max(smoothness, 0.0)) + roughness);
    return lerp(normal, reflection, lerpFactor);
}

float3 uerFresnel(float3 specular, float LdotH) {
    const float f0 = 0.360166; // ((0.25 - 1.000277)/(0.25 + 1.000277))^2
    return specular * (f0 + (1.0 - f0) * exp2((-5.55473 * LdotH - 6.98316) * LdotH));
}

float uerVisibility(float NdotL, float NdotV) {
    return (NdotL * NdotV) / max(1e-7, max(NdotL, NdotV));
}

float uerDistribution(float NdotH, float roughness) {
    float r2 = roughness * roughness;
    float tmp = (NdotH * r2 - NdotH) * NdotH + 1.0;
    return r2 / max(tmp * tmp, 1e-7);
}

float3 uerDiffuse(float3 diffColor, float roughness, float NdotV) {
    return diffColor * (1.0 / PI) * pow(max(NdotV, 1e-4), 0.5 + 0.3 * roughness);
}

float3 uerGetPBRLight(
    float rad,
    float3 lightVec,
    float3 normal,
    float3 toCamera,
    float roughness,
    float3 specColor,
    float3 diffColor
) {
    float radius = rad / 100.0;
    float radius2 = radius * radius;
    float distToLightSqrd = max(dot(lightVec, lightVec), 1e-8);
    float invDistToLight = rsqrt(distToLightSqrd);
    float sinAlpha = sqrt(saturate(radius2 / distToLightSqrd));

    float ndl = dot(normal, lightVec * invDistToLight);
    if (ndl < sinAlpha) {
        ndl = max(ndl, -sinAlpha);
        ndl = ((sinAlpha + ndl) * (sinAlpha + ndl)) / max(4.0 * sinAlpha, 1e-6);
    }

    float3 R = 2.0 * dot(toCamera, normal) * normal - toCamera;
    R = uerSpecularDominantDir(normal, R, roughness);

    float3 closestPointOnRay = dot(lightVec, R) * R;
    float3 centerToRay = closestPointOnRay - lightVec;
    float invDistToRay = rsqrt(max(dot(centerToRay, centerToRay), 1e-8));
    float3 closestPointOnSphere = lightVec + centerToRay * saturate(radius * invDistToRay);

    float3 L = normalize(closestPointOnSphere);
    float3 h = normalize(toCamera + L);
    float hdn = saturate(dot(h, normal));
    float ndv = saturate(dot(normal, toCamera));
    float hdl = saturate(dot(h, L));
    ndl = max(ndl, 0.0);

    float3 diffuseFactor = uerDiffuse(diffColor, roughness, ndv) * ndl;
    float3 fresnelTerm = uerFresnel(specColor, hdl);
    float distTerm = uerDistribution(hdn, roughness);
    float visTerm = uerVisibility(ndl, ndv);
    float3 specularFactor = distTerm * visTerm * fresnelTerm * ndl / PI;
    return diffuseFactor + specularFactor;
}

float uerRampFallback(float t) {
    if (t >= 1.0) return 0.0;
    if (t <= 0.625) return 1.0;
    float u = (t - 0.625) / 0.375;
    return saturate(1.0 - pow(u, 1.35));
}

float3 uerEvalSingleLight(
    DeferredLight lt,
    float3 worldPos,
    float3 N,
    float3 eyeVector,
    float rough,
    float3 F0,
    float3 diffColor,
    SamplerState smpLin
) {
    float3 lightDir;
    float diff;
    float3 ltColor = lt.colorAndType.rgb;

    if (lt.colorAndType.w < 0.5) {
        lightDir = normalize(lt.dirAndScatter.xyz);
        diff = saturate(dot(N, lightDir));
    } else {
        float3 lightVecScaled = (lt.posAndInvRange.xyz - worldPos) * lt.posAndInvRange.w;
        float len = length(lightVecScaled);
        if (len >= 1.0 || len < 1e-6) {
            return float3(0.0, 0.0, 0.0);
        }
        lightDir = lightVecScaled / len;
        float ramp = ((lt.flags & 2u) != 0u)
            ? heapTex2D(lt.rampTexIdx).SampleLevel(smpLin, float2(len, 0.5), 0.0).r
            : uerRampFallback(len);
        diff = saturate(dot(N, lightDir)) * ramp;

        if (lt.colorAndType.w > 1.5) {
            if ((lt.flags & 4u) != 0u) {
                float4 sp = mul(lt.spotViewProj, float4(worldPos, 1.0));
                if (sp.w <= 0.0001) {
                    return float3(0.0, 0.0, 0.0);
                }
                float2 suv = (sp.xy / sp.w) * 0.5 + 0.5;
                if (suv.x <= 0.0 || suv.x >= 1.0 || suv.y <= 0.0 || suv.y >= 1.0) {
                    return float3(0.0, 0.0, 0.0);
                }
                if ((lt.flags & 1u) != 0u) {
                    ltColor *= heapTex2D(lt.spotTexIdx).SampleLevel(smpLin, suv, 0.0).rgb;
                } else {
                    float2 d = suv * 2.0 - 1.0;
                    ltColor *= saturate(1.0 - dot(d, d));
                }
            } else {
                float c = dot(-lightDir, normalize(lt.dirAndScatter.xyz));
                ltColor *= smoothstep(0.5, 0.9, c);
            }
        }
    }

    if (diff <= 0.0001) {
        return float3(0.0, 0.0, 0.0);
    }
    diff *= 12.0; // Exact UER Shade.fx:244
    float3 brdf = uerGetPBRLight(0.5, lightDir, N, eyeVector, rough, F0, diffColor);
    return brdf * ltColor * (diff / PI);
}

float3 uerGetIBL(
    uint32_t envCubeIdx,
    SamplerState smp,
    float3 worldPos,
    float3 eyePos,
    float3 N,
    float3 worldNorm,
    float4 tangent,
    float2 uv0,
    uint32_t flags,
    uint32_t normalTexIdx,
    float3 albedoRgb,
    float3 diffRgb,
    float metal,
    float rough,
    float3 amb
) {
    float3 viewDir = normalize(worldPos - eyePos);
    float3 reflectN = N;
    if ((flags & 256u) != 0u) {
        float3 reflectBump = ((flags & 2u) != 0u)
            ? reconstructNormalBC5(heapTex2D(normalTexIdx).Sample(smp, uv0).rg)
            : float3(0.0, 0.0, 1.0);
        float2 fakeCurve = (frac(uv0) - 0.5) * 2.0;
        reflectBump.xy += fakeCurve * 0.3;
        reflectBump = normalize(reflectBump);
        float3 T = normalize(tangent.xyz);
        float3 B = cross(normalize(worldNorm), T) * tangent.w;
        reflectN = normalize(T * reflectBump.x + B * reflectBump.y + normalize(worldNorm) * reflectBump.z);
    }
    float rEff = max(rough, 0.001);
    float3 R = normalize(reflect(viewDir, reflectN));
    float smoothness = 1.0 - rEff;
    float lerpFactor = smoothness * (sqrt(max(smoothness, 0.0)) + rEff);
    R = normalize(lerp(reflectN, R, lerpFactor));

    float ndv = saturate(dot(-viewDir, reflectN));
    float mipSelect = clamp((rEff * 12.0 - pow(rEff, 6.0) * 1.5) * 2.0, 0.0, 8.0);
    TextureCube envCube = heapTexCube(envCubeIdx);
    float3 cubeS = envCube.SampleLevel(smp, R, mipSelect).rgb;
    float3 cubeD = envCube.SampleLevel(smp, reflectN, 7.0).rgb;

    float3 brightness = clamp(amb, 0.0, 1.0);
    float3 darkCut = clamp((amb - 1.0) * 0.1, 0.0, 0.25);
    float3 expP = max(float3(1.0, 1.0, 1.0), amb);
    float3 hdrCubeS = pow(max(cubeS + darkCut, 0.0), expP);
    hdrCubeS += max(hdrCubeS - 1.0, 0.0) * 5.0;
    float3 hdrCubeD = pow(max(cubeD + darkCut, 0.0), expP);
    hdrCubeD += max(hdrCubeD - 1.0, 0.0) * 5.0;

    float3 F0 = lerp(float3(0.07, 0.07, 0.07), albedoRgb, metal);
    float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    float4 c1 = float4( 1.0,  0.0425,  1.0,  -0.04);
    float4 rs = rEff * c0 + c1;
    float a004s = min(rs.x * rs.x, exp2(-9.28 * ndv)) * rs.x + rs.y;
    float2 ABs = float2(-1.04, 1.04) * a004s + rs.zw;
    float3 envSpec = max(F0 * ABs.x + ABs.y, 0.0);
    float4 rd = c0 + c1;
    float a004d = min(rd.x * rd.x, exp2(-9.28 * ndv)) * rd.x + rd.y;
    float2 ABd = float2(-1.04, 1.04) * a004d + rd.zw;
    float3 envDiff = max(diffRgb * ABd.x + ABd.y, 0.0);
    return pow(max((hdrCubeS * envSpec + hdrCubeD * envDiff) * brightness, 0.0), float3(0.707, 0.707, 0.707));
}

float3 applyBaseEmissiveAndIbl(
    Draw3DArgs* args,
    SamplerState smp,
    float3 worldPos,
    float3 N,
    float3 worldNorm,
    float4 tangent,
    float2 uv0,
    float3 albedoRgb,
    float3 diffRgb,
    float metal,
    float rough,
    float3 amb,
    bool fullbright
) {
    float3 c = diffRgb * amb;
    if ((args->flags & 8u) != 0u) {
        c += heapTex2D(args->emissiveTexIdx).Sample(smp, uv0).rgb * args->materialParams.z;
    } else if ((args->flags & 64u) != 0u) {
        c *= args->materialParams.z;
    }
    if ((args->flags & 128u) != 0u && !fullbright) {
        c += uerGetIBL(
            args->envCubeIdx, smp, worldPos, args->eyePosAndFlags.xyz, N,
            worldNorm, tangent, uv0, args->flags, args->normalTexIdx,
            albedoRgb, diffRgb, metal, rough, amb
        );
    }
    return c;
}

float3 uerColorCorrection(float3 c, float2 screenPos) {
    // Exact UER PostEffects/ColorCorrection.fx:42-83 (Offset=-0.0090, Saturation=1.4) + IGN anti-banding dither.
    c = saturate(saturate(c) - 0.0090);
    float luma = dot(c, float3(0.299, 0.587, 0.114));
    c = saturate(lerp(float3(luma, luma, luma), c, 1.4));
    return ignDither(c, screenPos);
}
