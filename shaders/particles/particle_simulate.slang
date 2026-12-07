#include "particles/particle_common.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ParticleFrameParams> frameParams;
[[vk::binding(1, 0)]] StructuredBuffer<EmitterDesc> emitters;
[[vk::binding(2, 0)]] StructuredBuffer<uint> historyState;
[[vk::binding(3, 0)]] StructuredBuffer<Particle> particlesSrc;
[[vk::binding(4, 0)]] Texture2D<float> sceneDepth;
[[vk::binding(5, 0)]] RWStructuredBuffer<Particle> particlesDst;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> frameCounters;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> binIndirectArgs;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    ParticleFrameParams fp = frameParams[0];
    uint capacity = fp.counts.x;
    uint idx = dispatchThreadID.x;
    if (idx >= capacity) {
        return;
    }
    if (fp.flags.x != 0u || historyState[1] != PARTICLE_MAGIC) {
        return;
    }
    uint prevAlive = min(historyState[0], capacity);
    if (idx >= prevAlive) {
        return;
    }

    Particle p = particlesSrc[idx];
    float dt = fp.cameraPosDt.w;
    float age = p.posAge.w + dt;
    float maxLife = p.velLife.w;
    if (maxLife <= 0.0 || age >= maxLife) {
        return;
    }

    uint packed = asuint(p.sizeFlags.w);
    uint flags = unpackParticleFlags(packed);
    uint emitterIdx = min(unpackEmitterIndex(packed), max(fp.counts.y, 1u) - 1u);
    EmitterDesc em = emitters[emitterIdx];

    float3 pos = p.posAge.xyz + fp.rebaseShift.xyz;
    float3 vel = p.velLife.xyz;

    // External forces: gravity + wind coupling + 3D divergence-free curl turbulence.
    float3 accel = em.gravityTurb.xyz;
    float windScale = em.turbWindSize.y;
    if (windScale != 0.0) {
        accel += (fp.windVec.xyz - vel) * windScale;
    }
    float turbStrength = em.gravityTurb.w;
    if (turbStrength > 0.0) {
        float freq = max(em.turbWindSize.x, 0.01);
        float3 samplePos = pos * freq + float3(0.0, fp.cameraRight.w * 0.35, 0.0);
        accel += curlNoise3D(samplePos) * turbStrength;
    }

    vel += accel * dt;
    float drag = max(em.speedLife.w, 0.0);
    if (drag > 0.0) {
        vel *= exp(-drag * dt);
    }

    float3 nextPos = pos + vel * dt;

    // Optional screen-space depth-buffer collision bounce (reverse-Z).
    if ((flags & PARTICLE_FLAG_DEPTH_COLLIDE) != 0u) {
        float4 clip = mul(fp.viewProj, float4(nextPos, 1.0));
        if (clip.w > 1e-4) {
            float3 ndc = clip.xyz / clip.w;
            if (ndc.x >= -1.0 && ndc.x <= 1.0 && ndc.y >= -1.0 && ndc.y <= 1.0 && ndc.z > 0.0 && ndc.z < 1.0) {
                int2 px = clamp(
                    int2((ndc.xy * 0.5 + 0.5) * float2(fp.dims.xy)),
                    int2(0, 0),
                    int2(fp.dims.xy) - int2(1, 1)
                );
                float surfDepth = sceneDepth.Load(int3(px, 0));
                if (surfDepth > 1e-6) {
                    float nearP = fp.cameraUp.w;
                    float farP = fp.rebaseShift.w;
                    float partLin = linearizeReverseZ(ndc.z, nearP, farP);
                    float surfLin = linearizeReverseZ(surfDepth, nearP, farP);
                    float penetration = partLin - surfLin;
                    if (penetration > 0.0 && penetration < 0.75) {
                        // Estimate screen-space surface normal via finite depth differences.
                        int2 pxR = min(px + int2(1, 0), int2(fp.dims.xy) - int2(1, 1));
                        int2 pxD = min(px + int2(0, 1), int2(fp.dims.xy) - int2(1, 1));
                        float dR = sceneDepth.Load(int3(pxR, 0));
                        float dD = sceneDepth.Load(int3(pxD, 0));
                        float2 uvC = (float2(px) + 0.5) / float2(fp.dims.xy) * 2.0 - 1.0;
                        float2 uvR = (float2(pxR) + 0.5) / float2(fp.dims.xy) * 2.0 - 1.0;
                        float2 uvD = (float2(pxD) + 0.5) / float2(fp.dims.xy) * 2.0 - 1.0;
                        float4 wC = mul(fp.invViewProj, float4(uvC, surfDepth, 1.0));
                        float4 wR = mul(fp.invViewProj, float4(uvR, dR, 1.0));
                        float4 wD = mul(fp.invViewProj, float4(uvD, dD, 1.0));
                        float3 pC = wC.xyz / max(wC.w, 1e-6);
                        float3 pR = wR.xyz / max(wR.w, 1e-6);
                        float3 pD = wD.xyz / max(wD.w, 1e-6);
                        float3 surfN = safeNormalize(cross(pD - pC, pR - pC));
                        if (dot(surfN, fp.cameraPosDt.xyz - pC) < 0.0) {
                            surfN = -surfN;
                        }
                        if (dot(vel, surfN) < 0.0) {
                            float bounce = clamp(em.renderParams.z, 0.0, 0.98);
                            vel = reflect(vel, surfN) * bounce;
                            nextPos = pos + surfN * 0.02 + vel * (dt * 0.5);
                        }
                    }
                }
            }
        }
    }

    p.posAge = float4(nextPos, age);
    p.velLife = float4(vel, maxLife);

    uint dst;
    InterlockedAdd(frameCounters[0], 1u, dst);
    if (dst < capacity) {
        particlesDst[dst] = p;
        InterlockedMax(binIndirectArgs[0], (dst + 64u) / 64u);
    }
}
