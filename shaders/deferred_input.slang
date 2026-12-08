import common;

struct VSOut {
    float4 pos       : SV_Position;
    float3 worldPos  : TEXCOORD0;
    float3 worldNorm : TEXCOORD1;
    float2 uv0       : TEXCOORD2;
    float4 vcolor    : TEXCOORD3;
    float4 tangent   : TEXCOORD4;
};

[shader("vertex")]
VSOut vsMain(uint vid : SV_VertexID) {
    Draw3DArgs* args = (Draw3DArgs*)gPushPtr;
    PackedVertex3D* vb = (PackedVertex3D*)args->vertexBufPtr;
    PackedVertex3D v = vb[vid];

    SkinnedVertex sv = loadSkinnedVertex(args, v, vid);
    float4 wp = mul(args->world, float4(sv.pos, 1.0));
    VSOut o;
    o.pos = mul(args->viewProj, wp);
    o.worldPos = wp.xyz;
    o.worldNorm = normalize(mul((float3x3)args->world, sv.normal));
    o.uv0 = unpackHalf2(v.uv0Half);
    o.vcolor = unpackRgba8(v.colorRgba);
    o.tangent = float4(normalize(mul((float3x3)args->world, sv.tangent.xyz)), sv.tangent.w);
    return o;
}

// Forward+ / Deferred-compatible single-target output (also usable for G-buffer pass 0)
[shader("fragment")]
float4 fsMain(VSOut input) : SV_Target {
    Draw3DArgs* args = (Draw3DArgs*)gPushPtr;
    SamplerState smp = heapSampler(args->samplerIdx);

    float4 albedo = args->entityColor * input.vcolor;
    if ((args->flags & 1u) != 0u) {
        albedo *= heapTex2D(args->diffuseTexIdx).Sample(smp, input.uv0);
    }
    if (albedo.a < 0.01) {
        discard;
    }

    float3 N = sampleWorldNormal(args, smp, input.worldNorm, input.tangent, input.uv0);
    float2 rm = sampleRoughMetal(args, smp, input.uv0, N, (args->flags & 1024u) != 0u);
    float rough = rm.x;
    float metal = rm.y;
    bool fullbright = (args->flags & 32u) != 0u;
    float3 diffRgb = fullbright ? albedo.rgb : (albedo.rgb * (1.0 - metal));
    float3 amb = fullbright ? float3(1.0, 1.0, 1.0) : (args->ambientAndFogNear.rgb * 2.0);
    float3 lit = applyBaseEmissiveAndIbl(
        args, smp, input.worldPos, N, input.worldNorm, input.tangent, input.uv0,
        albedo.rgb, diffRgb, metal, rough, amb, fullbright
    );

    if ((args->flags & 16u) != 0u) {
        float dist = length(args->eyePosAndFlags.xyz - input.worldPos);
        float fogNear = args->ambientAndFogNear.w;
        float fogFar  = max(args->fogColorAndFar.w, fogNear + 0.001);
        float f = saturate((dist - fogNear) / (fogFar - fogNear));
        if ((args->flags & 512u) != 0u) {
            // Additive blend (EntityBlend 3): fade toward black so distant additive overlays never add fog haze!
            lit *= (1.0 - f);
        } else {
            lit = lerp(lit, args->fogColorAndFar.rgb, f);
        }
    }

    if ((args->flags & 2048u) != 0u) {
        // Multiply blend (EntityBlend 2): lerp toward neutral white by alpha so alpha=0 is transparent!
        lit = lerp(float3(1.0, 1.0, 1.0), lit, albedo.a);
    }

    // albedo.a ALREADY includes args->entityColor.a (do NOT double-multiply by materialParams.w!).
    return float4(lit, albedo.a);
}
