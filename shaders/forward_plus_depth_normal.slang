import common;

// Forward+ Pass 1 (SSAO Prepass-Normals mode): Depth + Packed World Normal Prepass.
// Writes Reversed-Z D32_SFLOAT depth + A2B10G10R10_UNORM (rg = oct(N), a = fullbright),
// matching Deferred G-Buffer normals so half-res SSAO gets exact normal-mapped detail!
struct VSOut {
    float4 pos       : SV_Position;
    float3 worldNorm : TEXCOORD0;
    float2 uv0       : TEXCOORD1;
    float  vcolorA   : TEXCOORD2;
    float4 tangent   : TEXCOORD3;
    nointerpolation uint32_t drawId : TEXCOORD4;
};

[shader("vertex")]
VSOut vsMain(uint vid : SV_VertexID, uint drawId : SV_DrawIndex) {
    Draw3DArgs* args = ((Draw3DArgs*)gPushPtr) + drawId;
    PackedVertex3D* vb = (PackedVertex3D*)args->vertexBufPtr;
    PackedVertex3D v = vb[vid];
    SkinnedVertex sv = loadSkinnedVertex(args, v, vid);
    VSOut o;
    o.pos = mul(args->viewProj, mul(args->world, float4(sv.pos, 1.0)));
    o.worldNorm = normalize(mul((float3x3)args->world, sv.normal));
    o.uv0 = unpackHalf2(v.uv0Half);
    o.vcolorA = float(v.colorRgba >> 24) * (1.0 / 255.0);
    o.tangent = float4(normalize(mul((float3x3)args->world, sv.tangent.xyz)), sv.tangent.w);
    o.drawId = drawId;
    return o;
}

[shader("fragment")]
float4 fsMain(VSOut input) : SV_Target {
    Draw3DArgs* args = ((Draw3DArgs*)gPushPtr) + input.drawId;
    SamplerState smp = heapSampler(args->samplerIdx);
    float a = args->entityColor.a * input.vcolorA;
    if ((args->flags & 1u) != 0u) {
        a *= heapTex2D(args->diffuseTexIdx).Sample(smp, input.uv0).a;
    }
    if (a < 0.5) {
        discard;
    }

    float3 N = sampleWorldNormal(args, smp, input.worldNorm, input.tangent, input.uv0);
    return float4(octEncode(N) * 0.5 + 0.5, 0.0, ((args->flags & 32u) != 0u) ? 1.0 : 0.0);
}
