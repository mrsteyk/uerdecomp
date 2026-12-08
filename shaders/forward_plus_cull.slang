import common;

// Forward+ Pass 2: 16x16 Tiled Light Culling Compute Shader (supports 1x, 4x, and 8x MSAA depth).
// Reads conservative [minZ, maxZ] across all MSAA depth samples in each 16x16 screen tile,
// builds the exact world-space tile AABB via invViewProj, and culls all scene lights in parallel.
struct ForwardPlusCullArgs {
    float4x4 invViewProj;
    uint64_t lightsPtr;
    uint64_t tileListPtr;
    uint32_t lightCount;
    uint32_t screenW;
    uint32_t screenH;
    uint32_t tilesX;
    uint32_t tilesY;
    uint32_t depthTexIdx;
    uint32_t msaaSamples; // 1, 4, or 8
    uint32_t pad0;
};

groupshared uint gMinDepthBits;
groupshared uint gMaxDepthBits;
groupshared uint gLightCount;
groupshared uint gLightIndices[63];
groupshared float3 gTileMin;
groupshared float3 gTileMax;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint3 dtid : SV_DispatchThreadID,
    uint gidx : SV_GroupIndex
) {
    ForwardPlusCullArgs* args = (ForwardPlusCullArgs*)gPushPtr;
    if (gid.x >= args->tilesX || gid.y >= args->tilesY) {
        return;
    }

    if (gidx == 0u) {
        gMinDepthBits = 0x7F7FFFFFu;
        gMaxDepthBits = 0u;
        gLightCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 1: Conservative min/max Reversed-Z depth reduction across all pixels & MSAA subsamples in tile
    if (dtid.x < args->screenW && dtid.y < args->screenH) {
        int2 px = int2(dtid.xy);
        uint localMin = 0x7F7FFFFFu;
        uint localMax = 0u;
        if (args->msaaSamples <= 1u) {
            float d = heapTex2D(args->depthTexIdx).Load(int3(px, 0)).r;
            if (d > 0.00001) {
                uint bits = asuint(d);
                localMin = bits;
                localMax = bits;
            }
        } else {
            Texture2DMS<float> msDep = heapTex2DMS(args->depthTexIdx);
            uint nSmp = args->msaaSamples;
            for (uint s = 0u; s < nSmp; ++s) {
                float d = msDep.Load(px, int(s)).r;
                if (d > 0.00001) {
                    uint bits = asuint(d);
                    localMin = min(localMin, bits);
                    localMax = max(localMax, bits);
                }
            }
        }
        if (localMax > 0u) {
            InterlockedMin(gMinDepthBits, localMin);
            InterlockedMax(gMaxDepthBits, localMax);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint tileIdx = gid.y * args->tilesX + gid.x;
    TileLights* tiles = (TileLights*)args->tileListPtr;

    // Empty / void tile (no geometry): 0 lights
    if (gMaxDepthBits == 0u) {
        if (gidx == 0u) {
            tiles[tileIdx].count = 0u;
        }
        return;
    }

    // Step 2: Thread 0 builds tight world-space AABB from all 8 corners of the tile's NDC sub-frustum
    if (gidx == 0u) {
        float minD = asfloat(gMinDepthBits);
        float maxD = asfloat(gMaxDepthBits);
        float invW = 1.0 / float(max(args->screenW, 1u));
        float invH = 1.0 / float(max(args->screenH, 1u));
        float x0 = (float(gid.x * 16u) * invW) * 2.0 - 1.0;
        float x1 = (float(min((gid.x + 1u) * 16u, args->screenW)) * invW) * 2.0 - 1.0;
        float y0 = (float(gid.y * 16u) * invH) * 2.0 - 1.0;
        float y1 = (float(min((gid.y + 1u) * 16u, args->screenH)) * invH) * 2.0 - 1.0;

        float3 wMin = float3(1e30, 1e30, 1e30);
        float3 wMax = float3(-1e30, -1e30, -1e30);
        [unroll] for (int cz = 0; cz < 2; ++cz) {
            float z = (cz == 0) ? minD : maxD;
            [unroll] for (int cy = 0; cy < 2; ++cy) {
                float y = (cy == 0) ? y0 : y1;
                [unroll] for (int cx = 0; cx < 2; ++cx) {
                    float x = (cx == 0) ? x0 : x1;
                    float4 wp = mul(args->invViewProj, float4(x, y, z, 1.0));
                    float3 p = wp.xyz / max(abs(wp.w), 1e-6);
                    wMin = min(wMin, p);
                    wMax = max(wMax, p);
                }
            }
        }
        gTileMin = wMin;
        gTileMax = wMax;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 3: Parallel sphere-vs-tile-AABB light culling across all 256 threads in the workgroup
    uint lCount = min(args->lightCount, 128u);
    if (args->lightsPtr != 0 && lCount > 0u) {
        DeferredLight* lights = (DeferredLight*)args->lightsPtr;
        float3 bMin = gTileMin;
        float3 bMax = gTileMax;
        for (uint i = gidx; i < lCount; i += 256u) {
            DeferredLight lt = lights[i];
            bool hit = false;
            if (lt.colorAndType.w < 0.5) {
                // Directional light always affects every geometry tile
                hit = true;
            } else {
                float3 pos = lt.posAndInvRange.xyz;
                float invR = max(lt.posAndInvRange.w, 1e-6);
                float range = 1.0 / invR;
                float3 closest = clamp(pos, bMin, bMax);
                float3 diff = pos - closest;
                hit = dot(diff, diff) <= (range * range);
            }
            if (hit) {
                uint slot;
                InterlockedAdd(gLightCount, 1u, slot);
                if (slot < 63u) {
                    gLightIndices[slot] = i;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 4: Write compacted per-tile light list to GPU memory
    uint finalCount = min(gLightCount, 63u);
    if (gidx == 0u) {
        tiles[tileIdx].count = finalCount;
    }
    for (uint k = gidx; k < finalCount; k += 256u) {
        tiles[tileIdx].indices[k] = gLightIndices[k];
    }
}
