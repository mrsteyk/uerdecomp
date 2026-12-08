import common;

// PackedVertex3D (28B) pulled via untyped GPU pointer from DEVICE_LOCAL VRAM megabuffer,
// driven by hardware indexed draw (cmd_draw_indexed) so the GPU's post-transform vertex cache works!
struct VSOut {
    float4 pos       : SV_Position;
    float3 worldPos  : TEXCOORD0;
    float3 worldNorm : TEXCOORD1;
    float2 uv0       : TEXCOORD2;
    float4 vcolor    : TEXCOORD3;
    float4 tangent   : TEXCOORD4;
    nointerpolation uint32_t drawId : TEXCOORD5;
};
struct GBufferOut {
    float4 albedoMetallic  : SV_Target0; // R8G8B8A8_UNORM (4B/px): rgb = albedo, a = metallic
    float4 normalRoughness : SV_Target1; // R10G10B10A2_UNORM (4B/px): rg = oct(N), b = roughness, a = fullbright
    float4 emissiveAmbient : SV_Target2; // B10G11R11_UFLOAT_PACK32 (4B/px): rgb = emissive + ambient + IBL
};

[shader("vertex")]
VSOut vsMain(uint vid : SV_VertexID, uint drawId : SV_DrawIndex) {
    Draw3DArgs* args = ((Draw3DArgs*)gPushPtr) + drawId;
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
    o.drawId = drawId;
    return o;
}

[shader("fragment")]
GBufferOut fsMain(VSOut input) {
    Draw3DArgs* args = ((Draw3DArgs*)gPushPtr) + input.drawId;
    SamplerState smp = heapSampler(args->samplerIdx);

    float4 albedo = args->entityColor * input.vcolor;
    if ((args->flags & 1u) != 0u) {
        albedo *= heapTex2D(args->diffuseTexIdx).Sample(smp, input.uv0);
    }
    if (albedo.a < 0.5) {
        discard;
    }

    float3 N = sampleWorldNormal(args, smp, input.worldNorm, input.tangent, input.uv0);
    float2 rm = sampleRoughMetal(args, smp, input.uv0, N, (args->flags & 1024u) != 0u);
    float rough = rm.x;
    float metal = rm.y;
    bool fullbright = (args->flags & 32u) != 0u;
    float3 diffRgb = albedo.rgb * (1.0 - metal);
    float3 amb = fullbright ? float3(1.0, 1.0, 1.0) : args->ambientAndFogNear.rgb;
    float3 emissive = applyBaseEmissiveAndIbl(
        args, smp, input.worldPos, N, input.worldNorm, input.tangent, input.uv0,
        albedo.rgb, diffRgb, metal, rough, amb, fullbright
    );
    GBufferOut o;
    o.albedoMetallic  = float4(albedo.rgb, metal);
    o.normalRoughness = float4(octEncode(N) * 0.5 + 0.5, rough, fullbright ? 1.0 : 0.0);
    o.emissiveAmbient = float4(max(emissive, 0.0), 1.0);
    return o;
}
