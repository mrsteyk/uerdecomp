import aa_common;

// Faithful Microsoft MiniEngine FXAAResolveWorkQueueCS.hlsl:
// Pads H and V queues to multiples of 64 with sentinel 0xFFFFFFFF and emits VkDispatchIndirectCommand[2].
[shader("compute")]
[numthreads(64, 1, 1)]
void csMain(uint GI : SV_GroupIndex) {
    FxaaCsResolveArgs* args = (FxaaCsResolveArgs*)gPushPtr;
    uint32_t* indirect = (uint32_t*)args->indirectPtr;
    uint32_t* workQueue = (uint32_t*)args->workQueuePtr;
    uint32_t* workCount = (uint32_t*)args->workCountPtr;

    uint halfCap = args->lastQueueIdx / 2u;
    uint countH = min(workCount[0], halfCap);
    uint countV = min(workCount[1], halfCap);

    uint paddedH = (countH + 63u) & ~63u;
    if (countH + GI < paddedH && countH + GI <= args->lastQueueIdx) {
        workQueue[countH + GI] = 0xFFFFFFFFu;
    }

    uint paddedV = (countV + 63u) & ~63u;
    if (countV + GI < paddedV && args->lastQueueIdx >= countV + GI) {
        workQueue[args->lastQueueIdx - countV - GI] = 0xFFFFFFFFu;
    }

    AllMemoryBarrierWithGroupSync();

    if (GI == 0u) {
        // VkDispatchIndirectCommand[0] (Horizontal edges)
        indirect[0] = paddedH >> 6;
        indirect[1] = 1u;
        indirect[2] = 1u;
        // VkDispatchIndirectCommand[1] (Vertical edges)
        indirect[3] = paddedV >> 6;
        indirect[4] = 1u;
        indirect[5] = 1u;
        // Reset atomic counters for next frame
        workCount[0] = 0u;
        workCount[1] = 0u;
    }
}
