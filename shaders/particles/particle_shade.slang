#include "particles/particle_common.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ParticleFrameParams> frameParams;
[[vk::binding(1, 0)]] StructuredBuffer<ProjectedParticle> projected;
[[vk::binding(2, 0)]] StructuredBuffer<uint> tileCounts;
[[vk::binding(3, 0)]] StructuredBuffer<uint> tileLists;
[[vk::binding(4, 0)]] Texture2D<float> sceneDepth;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> hdrColor;
[[vk::binding(6, 0)]] RWStructuredBuffer<MotionSample> motionSamples;

groupshared uint sIdx[128];
groupshared float sDepth[128];
groupshared uint sHasAlpha;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint groupIndex : SV_GroupIndex
) {
    ParticleFrameParams fp = frameParams[0];
    uint tx = groupID.x;
    uint ty = groupID.y;
    if (tx >= fp.dims.z || ty >= fp.dims.w) {
        return;
    }
    uint tileId = ty * fp.dims.z + tx;
    uint maxPerTile = min(fp.flags.y, 128u);
    uint count = min(tileCounts[tileId], maxPerTile);
    if (count == 0u) {
        return;
    }

    if (groupIndex == 0u) {
        sHasAlpha = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint tileBase = tileId * fp.flags.y;
    if (groupIndex < 128u) {
        if (groupIndex < count) {
            uint pIdx = tileLists[tileBase + groupIndex];
            ProjectedParticle pp = projected[pIdx];
            sIdx[groupIndex] = pIdx;
            sDepth[groupIndex] = pp.centerRadiusDepth.w;
            if ((asuint(pp.meta.y) & PARTICLE_FLAG_ALPHA_BLEND) != 0u) {
                InterlockedOr(sHasAlpha, 1u);
            }
        } else {
            sIdx[groupIndex] = 0xffffffffu;
            sDepth[groupIndex] = -1.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Sort alpha-blended tiles front-to-back (descending reverse-Z depth) in shared memory
    // so over/under alpha compositing is order-independent and flicker-free.
    if (sHasAlpha != 0u && count > 1u) {
        uint n = 1u;
        while (n < count && n < 128u) {
            n <<= 1u;
        }
        for (uint k = 2u; k <= n; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                if (groupIndex < n) {
                    uint ixj = groupIndex ^ j;
                    if (ixj > groupIndex) {
                        bool descending = (groupIndex & k) == 0u;
                        float da = sDepth[groupIndex];
                        float db = sDepth[ixj];
                        uint ia = sIdx[groupIndex];
                        uint ib = sIdx[ixj];
                        bool aAfterB = (da < db) || (da == db && ia > ib);
                        if (descending ? aAfterB : !aAfterB) {
                            sDepth[groupIndex] = db;
                            sDepth[ixj] = da;
                            sIdx[groupIndex] = ib;
                            sIdx[ixj] = ia;
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }

    uint2 xy = dispatchThreadID.xy;
    if (xy.x >= fp.dims.x || xy.y >= fp.dims.y) {
        return;
    }

    float2 pixelPos = float2(xy) + 0.5;
    float opaqueDepth = sceneDepth.Load(int3(xy, 0));
    float nearP = fp.cameraUp.w;
    float farP = fp.rebaseShift.w;
    bool hasOpaque = opaqueDepth > 1e-6;
    float opaqueLin = hasOpaque ? linearizeReverseZ(opaqueDepth, nearP, farP) : farP;

    float3 accumAdd = float3(0.0, 0.0, 0.0);
    float3 accumAlphaRgb = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;

    for (uint i = 0u; i < count; ++i) {
        uint pIdx = sIdx[i];
        ProjectedParticle pp = projected[pIdx];

        // Reverse-Z occlusion test (larger NDC depth = closer to camera).
        float pDepth = pp.centerRadiusDepth.w;
        if (hasOpaque && pDepth <= opaqueDepth) {
            continue;
        }

        // Capsule distance in screen pixels (reduces to circle when halfLen == 0).
        float2 d = pixelPos - pp.centerRadiusDepth.xy;
        float2 axis = pp.axisHalfLenSoft.xy;
        float halfLen = pp.axisHalfLenSoft.z;
        float proj = clamp(dot(d, axis), -halfLen, halfLen);
        float2 closest = axis * proj;
        float dist = length(d - closest);
        float radius = max(pp.centerRadiusDepth.z, 1.0);
        if (dist >= radius) {
            continue;
        }

        float normR = dist / radius;
        float radial = 1.0 - normR * normR;
        float glow = radial * radial;

        // Soft-particle depth fade against opaque geometry.
        float softFade = pp.axisHalfLenSoft.w;
        float depthFade = 1.0;
        if (hasOpaque && softFade > 1e-4) {
            float deltaLin = max(opaqueLin - pp.meta.x, 0.0);
            depthFade = saturate(deltaLin / softFade);
        }

        float alpha = saturate(pp.color.a * glow * depthFade);
        if (alpha <= 1e-5) {
            continue;
        }

        uint flags = asuint(pp.meta.y);
        if ((flags & PARTICLE_FLAG_ALPHA_BLEND) != 0u) {
            accumAlphaRgb += transmittance * (pp.color.rgb * alpha);
            transmittance *= (1.0 - alpha);
        } else {
            accumAdd += pp.color.rgb * alpha;
        }
    }

    if (transmittance < 0.99999 || any(accumAdd > float3(0.0, 0.0, 0.0))) {
        uint pixelIdx = xy.y * fp.dims.x + xy.x;
        float4 base = hdrColor[pixelIdx];
        float3 finalRgb = base.rgb * transmittance + accumAlphaRgb + accumAdd;
        hdrColor[pixelIdx] = float4(finalRgb, base.a);
        if (fp.flags.w != 0u) {
            float addLuma = dot(accumAdd, float3(0.2126, 0.7152, 0.0722));
            float reactive = saturate(max(1.0 - transmittance, addLuma / (addLuma + 0.35)));
            if (reactive > 0.02) {
                motionSamples[pixelIdx].flags = packMotionReactive(motionSamples[pixelIdx].flags, reactive);
            }
        }
    }
}
