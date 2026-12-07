#include "particles/particle_common.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ParticleFrameParams> frameParams;
[[vk::binding(1, 0)]] StructuredBuffer<EmitterDesc> emitters;
[[vk::binding(2, 0)]] StructuredBuffer<Particle> particlesDst;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> frameCounters;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> historyState;
[[vk::binding(5, 0)]] RWStructuredBuffer<ProjectedParticle> projected;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> tileCounts;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> tileLists;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    ParticleFrameParams fp = frameParams[0];
    uint capacity = fp.counts.x;
    bool readOnlyView = fp.flags.z != 0u;
    uint aliveCount = readOnlyView
        ? (historyState[1] == PARTICLE_MAGIC ? min(historyState[0], capacity) : 0u)
        : min(frameCounters[0], capacity);
    uint idx = dispatchThreadID.x;

    // Publish finalized alive count to persistent history buffer and host-readable stats slot.
    if (idx == 0u) {
        if (!readOnlyView) {
            historyState[0] = aliveCount;
            historyState[1] = PARTICLE_MAGIC;
            historyState[2] = fp.counts.w;
            historyState[3] = fp.counts.y;
        }
        frameCounters[1] = aliveCount;
    }

    if (idx >= aliveCount) {
        return;
    }

    Particle p = particlesDst[idx];
    float life = max(p.velLife.w, 1e-4);
    float t = saturate(p.posAge.w / life);

    float4 clip = mul(fp.viewProj, float4(p.posAge.xyz, 1.0));
    if (clip.w <= 1e-4) {
        return;
    }
    float3 ndc = clip.xyz / clip.w;
    if (ndc.z <= 0.0 || ndc.z >= 1.0) {
        return;
    }

    float2 viewport = float2(fp.dims.xy);
    float2 screenPos = (ndc.xy * 0.5 + 0.5) * viewport;

    // Project world-space particle radius into screen pixels.
    float worldRadius = max(lerp(p.sizeFlags.x, p.sizeFlags.y, t), 1e-4);
    float4 edgeClip = mul(fp.viewProj, float4(p.posAge.xyz + fp.cameraRight.xyz * worldRadius, 1.0));
    float2 edgeScreen = (edgeClip.xy / max(edgeClip.w, 1e-4) * 0.5 + 0.5) * viewport;
    float radiusPx = clamp(length(edgeScreen - screenPos), 1.0, 96.0);

    // Optional velocity-aligned motion streak.
    float stretch = max(p.sizeFlags.z, 0.0);
    float2 axis = float2(1.0, 0.0);
    float halfLenPx = 0.0;
    if (stretch > 0.0 && dot(p.velLife.xyz, p.velLife.xyz) > 1e-6) {
        float3 tipWorld = p.posAge.xyz + p.velLife.xyz * (stretch * 0.025);
        float4 tipClip = mul(fp.viewProj, float4(tipWorld, 1.0));
        if (tipClip.w > 1e-4) {
            float2 tipScreen = (tipClip.xy / tipClip.w * 0.5 + 0.5) * viewport;
            float2 delta = tipScreen - screenPos;
            float len = length(delta);
            if (len > 0.5) {
                axis = delta / len;
                halfLenPx = min(len, 64.0);
            }
        }
    }

    float2 extentPx = abs(axis) * halfLenPx + float2(radiusPx, radiusPx);
    float2 minPx = screenPos - extentPx;
    float2 maxPx = screenPos + extentPx;
    if (maxPx.x < 0.0 || maxPx.y < 0.0 || minPx.x >= viewport.x || minPx.y >= viewport.y) {
        return;
    }

    uint packed = asuint(p.sizeFlags.w);
    uint flags = unpackParticleFlags(packed);
    uint emitterIdx = min(unpackEmitterIndex(packed), max(fp.counts.y, 1u) - 1u);
    float softFade = max(emitters[emitterIdx].renderParams.y, 0.0);

    // Smooth fade-in and fade-out envelope.
    float envIn = smoothstep(0.0, 0.08, t);
    float envOut = 1.0 - smoothstep(0.75, 1.0, t);
    float4 col = lerp(p.colorStart, p.colorEnd, t);
    col.a *= envIn * envOut;

    ProjectedParticle pp;
    pp.centerRadiusDepth = float4(screenPos, radiusPx, ndc.z);
    pp.axisHalfLenSoft = float4(axis, halfLenPx, softFade);
    pp.color = col;
    float linDepth = linearizeReverseZ(ndc.z, fp.cameraUp.w, fp.rebaseShift.w);
    pp.meta = float4(linDepth, asfloat(flags), col.a, 0.0);
    projected[idx] = pp;

    uint tilesX = fp.dims.z;
    uint tilesY = fp.dims.w;
    uint maxPerTile = fp.flags.y;
    int tx0 = clamp(int(floor(minPx.x / float(PARTICLE_TILE_SIZE))), 0, int(tilesX) - 1);
    int ty0 = clamp(int(floor(minPx.y / float(PARTICLE_TILE_SIZE))), 0, int(tilesY) - 1);
    int tx1 = clamp(int(floor(maxPx.x / float(PARTICLE_TILE_SIZE))), 0, int(tilesX) - 1);
    int ty1 = clamp(int(floor(maxPx.y / float(PARTICLE_TILE_SIZE))), 0, int(tilesY) - 1);

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            uint tileId = uint(ty) * tilesX + uint(tx);
            uint slot;
            InterlockedAdd(tileCounts[tileId], 1u, slot);
            if (slot < maxPerTile) {
                tileLists[tileId * maxPerTile + slot] = idx;
            }
        }
    }
}
