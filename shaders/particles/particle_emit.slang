#include "particles/particle_common.slang"

[[vk::binding(0, 0)]] StructuredBuffer<ParticleFrameParams> frameParams;
[[vk::binding(1, 0)]] StructuredBuffer<EmitterDesc> emitters;
[[vk::binding(2, 0)]] RWStructuredBuffer<Particle> particlesDst;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> frameCounters;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> binIndirectArgs;

inline void buildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float3 up = abs(n.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    t = safeNormalize(cross(up, n));
    b = cross(n, t);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    ParticleFrameParams fp = frameParams[0];
    uint gid = dispatchThreadID.x;
    uint totalSpawn = fp.counts.z;
    if (gid >= totalSpawn) {
        return;
    }

    // Locate emitter owning spawn index `gid`.
    uint emitterCount = fp.counts.y;
    uint emitterIdx = 0u;
    bool found = false;
    for (uint i = 0u; i < emitterCount; ++i) {
        uint start = emitters[i].spawnCounts.x;
        uint count = emitters[i].spawnCounts.y;
        if (gid >= start && gid < start + count) {
            emitterIdx = i;
            found = true;
            break;
        }
    }
    if (!found) {
        return;
    }

    EmitterDesc em = emitters[emitterIdx];
    uint localIdx = gid - em.spawnCounts.x;
    uint rng = pcgHash(em.spawnCounts.z ^ (fp.counts.w * 2654435761u) ^ (localIdx * 2246822519u + 13u));

    float3 emitDir = safeNormalize(em.directionSpeed.xyz);
    float3 tangent, bitangent;
    buildOrthonormalBasis(emitDir, tangent, bitangent);

    // Sample emission offset by shape kind.
    uint shapeKind = asuint(em.originShape.w);
    float3 offset = float3(0.0, 0.0, 0.0);
    if (shapeKind == 1u) {
        // Uniform sphere volume.
        float u = hashToUnitFloat(rng);
        float v = hashToUnitFloat(rng);
        float w = hashToUnitFloat(rng);
        float z = 2.0 * u - 1.0;
        float phi = TWO_PI * v;
        float rXY = sqrt(max(1.0 - z * z, 0.0));
        float rad = em.shapeParams.x * pow(w, 1.0 / 3.0);
        offset = float3(rXY * cos(phi), z, rXY * sin(phi)) * rad;
    } else if (shapeKind == 2u) {
        // Uniform box volume.
        float3 u = float3(hashToUnitFloat(rng), hashToUnitFloat(rng), hashToUnitFloat(rng)) * 2.0 - 1.0;
        offset = u * em.shapeParams.xyz;
    } else if (shapeKind == 3u) {
        // Disk base for cone emission.
        float r = sqrt(hashToUnitFloat(rng)) * em.shapeParams.x;
        float ang = TWO_PI * hashToUnitFloat(rng);
        offset = (tangent * cos(ang) + bitangent * sin(ang)) * r;
    }

    // Sample velocity direction within cone spread.
    float spread = max(em.shapeParams.w, 0.0);
    if (shapeKind == 3u) {
        spread = max(spread, em.shapeParams.y);
    }
    float cosMax = cos(min(spread, PI));
    float cosTheta = lerp(1.0, cosMax, hashToUnitFloat(rng));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float phi = TWO_PI * hashToUnitFloat(rng);
    float3 dir = safeNormalize(
        emitDir * cosTheta + (tangent * cos(phi) + bitangent * sin(phi)) * sinTheta
    );

    float speed = lerp(em.directionSpeed.w, em.speedLife.x, hashToUnitFloat(rng));
    float life = max(lerp(em.speedLife.y, em.speedLife.z, hashToUnitFloat(rng)), 0.05);

    // Sub-frame age stagger prevents clumped sheets at high emit rates.
    float dt = fp.cameraPosDt.w;
    float initialAge = hashToUnitFloat(rng) * min(dt, life * 0.25);
    float3 pos = em.originShape.xyz + offset + dir * (speed * initialAge);

    uint dst;
    InterlockedAdd(frameCounters[0], 1u, dst);
    if (dst >= fp.counts.x) {
        return;
    }
    InterlockedMax(binIndirectArgs[0], (dst + 64u) / 64u);

    Particle p;
    p.posAge = float4(pos, initialAge);
    p.velLife = float4(dir * speed, life);
    p.colorStart = em.colorStart;
    p.colorEnd = em.colorEnd;
    uint flags = asuint(em.renderParams.w);
    p.sizeFlags = float4(
        em.turbWindSize.z,
        em.turbWindSize.w,
        em.renderParams.x,
        asfloat(packParticleFlags(flags, emitterIdx))
    );
    particlesDst[dst] = p;
}
