#include "particles/particle_common.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ParticleFrameParams> frameParams;
[[vk::binding(1, 0)]] StructuredBuffer<ProjectedParticle> projected;
[[vk::binding(2, 0)]] StructuredBuffer<uint> tileCounts;
[[vk::binding(3, 0)]] StructuredBuffer<uint> tileLists;
[[vk::binding(4, 0)]] Texture2D<float> sceneDepth;
[[vk::binding(5, 0)]] RWStructuredBuffer<float4> hdrColor;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    ParticleFrameParams fp = frameParams[0];
    uint2 xy = dispatchThreadID.xy;
    if (xy.x >= fp.dims.x || xy.y >= fp.dims.y) {
        return;
    }

    uint tx = xy.x / PARTICLE_TILE_SIZE;
    uint ty = xy.y / PARTICLE_TILE_SIZE;
    uint tileId = ty * fp.dims.z + tx;
    uint maxPerTile = fp.flags.y;
    uint count = min(tileCounts[tileId], maxPerTile);
    if (count == 0u) {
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

    uint tileBase = tileId * maxPerTile;
    for (uint i = 0u; i < count; ++i) {
        uint pIdx = tileLists[tileBase + i];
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
    }
}
