import common;

// Forward+ Pass 1: Depth Prepass (Reversed-Z D32_SFLOAT, MSAA 1x/4x/8x, ReBAR MDI).
// Uses Draw3DArgs[] directly via gPushPtr + SV_DrawIndex, matching deferred_gbuffer.slang!
struct VSOut {
    float4 pos       : SV_Position;
    float2 uv0       : TEXCOORD0;
    float  vcolorA   : TEXCOORD1;
    nointerpolation uint32_t drawId : TEXCOORD2;
};

[shader("vertex")]
VSOut vsMain(uint vid : SV_VertexID, uint drawId : SV_DrawIndex) {
    Draw3DArgs* args = ((Draw3DArgs*)gPushPtr) + drawId;
    PackedVertex3D* vb = (PackedVertex3D*)args->vertexBufPtr;
    PackedVertex3D v = vb[vid];
    float3 pos = loadSkinnedPos(args, v, vid);
    VSOut o;
    o.pos = mul(args->viewProj, mul(args->world, float4(pos, 1.0)));
    o.uv0 = unpackHalf2(v.uv0Half);
    o.vcolorA = float(v.colorRgba >> 24) * (1.0 / 255.0);
    o.drawId = drawId;
    return o;
}

[shader("fragment")]
void fsMain(VSOut input) {
    Draw3DArgs* args = ((Draw3DArgs*)gPushPtr) + input.drawId;
    float a = args->entityColor.a * input.vcolorA;
    if ((args->flags & 1u) != 0u) {
        SamplerState smp = heapSampler(args->samplerIdx);
        a *= heapTex2D(args->diffuseTexIdx).Sample(smp, input.uv0).a;
    }
    if (a < 0.5) {
        discard;
    }
}
