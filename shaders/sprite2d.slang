import common;

// Per-draw 2D quad / sprite / text / line / rect parameters stored in GPU scratch buffer.
struct Draw2DArgs {
    // NDC rect: (x0, y0, x1, y1)
    float4 rectNdc;
    // UV rect: (u0, v0, u1, v1)
    float4 uvRect;
    // RGBA tint color
    float4 color;
    // Descriptor heap indices
    uint32_t texIdx;
    uint32_t samplerIdx;
    // flags: bit0 = useTexture, bit1 = alphaMaskBlack (Blitz3D MaskImage), bit2 = alphaOnlyFont
    uint32_t flags;
    uint32_t pad0;
};

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

[shader("vertex")]
VSOut vsMain(uint vid : SV_VertexID) {
    Draw2DArgs* args = (Draw2DArgs*)gPushPtr;
    // Triangle strip / 6-vertex quad: 0:(0,0), 1:(1,0), 2:(0,1), 3:(0,1), 4:(1,0), 5:(1,1)
    static const float2 corners[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(0.0, 1.0),
        float2(0.0, 1.0), float2(1.0, 0.0), float2(1.0, 1.0)
    };
    float2 c = corners[vid % 6];
    float2 ndc = lerp(args->rectNdc.xy, args->rectNdc.zw, c);
    float2 uv  = lerp(args->uvRect.xy, args->uvRect.zw, c);

    VSOut o;
    o.pos = float4(ndc, 0.0, 1.0);
    o.uv  = uv;
    return o;
}

[shader("fragment")]
float4 fsMain(VSOut input) : SV_Target {
    Draw2DArgs* args = (Draw2DArgs*)gPushPtr;
    float4 col = args->color;
    if ((args->flags & 1u) != 0u) {
        Texture2D tex = heapTex2D(args->texIdx);
        SamplerState smp = heapSampler(args->samplerIdx);
        float4 t;
        if ((args->flags & 16u) != 0u) {
            // Smooth 16-tap dual-ring golden-angle blur (eliminates coarse 3x3 ghosting grid)
            float r = clamp(args->color.a, 0.05, 1.0) * 0.0038;
            float2 aspect = float2(1.0, 1.777);
            t = tex.Sample(smp, input.uv) * 0.16;
            [unroll] for (int k = 0; k < 8; ++k) {
                float a0 = float(k) * 0.78539816;
                float a1 = a0 + 0.39269908;
                t += tex.Sample(smp, input.uv + float2(cos(a0), sin(a0)) * aspect * (r * 0.45)) * 0.065;
                t += tex.Sample(smp, input.uv + float2(cos(a1), sin(a1)) * aspect * r) * 0.04;
            }
        } else {
            t = tex.Sample(smp, input.uv);
        }
        if ((args->flags & 2u) != 0u) {
            if (t.r < 0.004 && t.g < 0.004 && t.b < 0.004) {
                discard;
            }
        }
        if ((args->flags & 4u) != 0u) {
            col.a *= t.a;
        } else {
            col *= t;
        }
    }
    if ((args->flags & 8u) != 0u) {
        // Blitz3D Multiply blend (EntityBlend=2): lerp toward 1.0 by alpha for DST_COLOR*SRC_COLOR
        col.rgb = lerp(float3(1.0, 1.0, 1.0), col.rgb, col.a);
        col.a = 1.0;
    }
    return col;
}
