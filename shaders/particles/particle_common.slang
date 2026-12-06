#pragma once
#include "common/math.slang"

static const uint PARTICLE_MAGIC = 0x50525443u; // "PRTC"
static const uint PARTICLE_TILE_SIZE = 16u;
static const uint PARTICLE_MAX_PER_TILE = 128u;
static const uint PARTICLE_FLAG_ALPHA_BLEND = 1u;
static const uint PARTICLE_FLAG_DEPTH_COLLIDE = 2u;

// 80 bytes (5 x float4), std430-aligned.
struct Particle {
    float4 posAge;      // xyz = world position, w = current age (seconds)
    float4 velLife;     // xyz = world velocity, w = max lifetime (seconds)
    float4 colorStart;  // linear HDR start RGBA
    float4 colorEnd;    // linear HDR end RGBA
    float4 sizeFlags;   // x = sizeStart, y = sizeEnd, z = velocityStretch, w = asfloat(flags_emitter)
};

// 160 bytes (10 x float4), std430-aligned.
struct EmitterDesc {
    float4 originShape;    // xyz = world origin, w = asfloat(shapeKind: 0=Point,1=Sphere,2=Box,3=Cone)
    float4 shapeParams;    // xyz = halfExtents / (radius, coneAngleRad, 0), w = spreadRad
    float4 directionSpeed; // xyz = emit direction (unit), w = minSpeed
    float4 speedLife;      // x = maxSpeed, y = minLife, z = maxLife, w = drag
    float4 gravityTurb;    // xyz = gravity, w = turbulenceStrength
    float4 turbWindSize;   // x = turbulenceFreq, y = windScale, z = sizeStart, w = sizeEnd
    float4 colorStart;     // linear HDR start RGBA
    float4 colorEnd;       // linear HDR end RGBA
    float4 renderParams;   // x = velocityStretch, y = softDepthFade, z = bounce, w = asfloat(flags)
    uint4  spawnCounts;    // x = spawnStartOffset, y = spawnCount, z = emitterSeed, w = reserved
};

// 256 bytes (16 x float4), std430-aligned.
struct ParticleFrameParams {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4   cameraPosDt;   // xyz = camera world pos, w = dt
    float4   cameraRight;   // xyz = camera right,     w = elapsed time
    float4   cameraUp;      // xyz = camera up,        w = near plane
    float4   rebaseShift;   // xyz = floating-origin delta, w = far plane
    float4   windVec;       // xyz = ambient wind, w = softDepthScale
    uint4    dims;          // x = width, y = height, z = tilesX, w = tilesY
    uint4    counts;        // x = capacity, y = emitterCount, z = totalSpawn, w = frameIndex
    uint4    flags;         // x = resetFlag, y = maxPerTile, z = reserved, w = reserved
};

// 64 bytes (4 x float4), compact projected screen-space particle for fast tile shading.
struct ProjectedParticle {
    float4 centerRadiusDepth; // x = px, y = py, z = radiusPx, w = ndcDepth (reverse-Z)
    float4 axisHalfLenSoft;   // xy = unit streak axis in screen px, z = halfLenPx, w = softFadeLinear
    float4 color;             // interpolated HDR RGBA
    float4 meta;              // x = linearDepth, y = asfloat(flags), z = alpha, w = reserved
};

inline uint packParticleFlags(uint flags, uint emitterIndex) {
    return (flags & 0xFFFFu) | ((emitterIndex & 0xFFFFu) << 16u);
}

inline uint unpackParticleFlags(uint packed) {
    return packed & 0xFFFFu;
}

inline uint unpackEmitterIndex(uint packed) {
    return (packed >> 16u) & 0xFFFFu;
}

// Smooth 3D gradient-hash value noise & curl field for organic GPU turbulence.
inline float hash31(float3 p) {
    uint3 q = uint3(int3(floor(p))) * uint3(1597334673u, 3812015801u, 2798796415u);
    uint n = (q.x ^ q.y ^ q.z) * 1597334673u;
    return float(n & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

inline float noise3D(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + float3(0, 0, 0));
    float n100 = hash31(i + float3(1, 0, 0));
    float n010 = hash31(i + float3(0, 1, 0));
    float n110 = hash31(i + float3(1, 1, 0));
    float n001 = hash31(i + float3(0, 0, 1));
    float n101 = hash31(i + float3(1, 0, 1));
    float n011 = hash31(i + float3(0, 1, 1));
    float n111 = hash31(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z) * 2.0 - 1.0;
}

inline float3 curlNoise3D(float3 p) {
    const float e = 0.1;
    float3 dx = float3(e, 0.0, 0.0);
    float3 dy = float3(0.0, e, 0.0);
    float3 dz = float3(0.0, 0.0, e);

    // Three decorrelated scalar potentials (psi_x, psi_y, psi_z).
    float3 oY = float3(31.416, -47.853, 12.793);
    float3 oZ = float3(-19.173, 58.291, -37.614);

    float dPsiZ_dy = (noise3D(p + oZ + dy) - noise3D(p + oZ - dy)) / (2.0 * e);
    float dPsiY_dz = (noise3D(p + oY + dz) - noise3D(p + oY - dz)) / (2.0 * e);
    float dPsiX_dz = (noise3D(p + dz)      - noise3D(p - dz))      / (2.0 * e);
    float dPsiZ_dx = (noise3D(p + oZ + dx) - noise3D(p + oZ - dx)) / (2.0 * e);
    float dPsiY_dx = (noise3D(p + oY + dx) - noise3D(p + oY - dx)) / (2.0 * e);
    float dPsiX_dy = (noise3D(p + dy)      - noise3D(p - dy))      / (2.0 * e);

    return float3(
        dPsiZ_dy - dPsiY_dz,
        dPsiX_dz - dPsiZ_dx,
        dPsiY_dx - dPsiX_dy
    );
}

inline float linearizeReverseZ(float ndcDepth, float nearPlane, float farPlane) {
    float denom = farPlane - ndcDepth * (farPlane - nearPlane);
    return (nearPlane * farPlane) / max(denom, 1e-6);
}
