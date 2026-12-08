#pragma once
#include "lighting/restir/restir_types.slang"
#include "lighting/restir/restir_math.slang"

// ============================================================================
// Standalone NVIDIA NRD ReLAX Shared Math, Geometry Edge-Stopping & History ABI
//   - Direct (Diffuse + Specular): 64-byte (4 x uint4) ping-pong cache-line history
//   - Indirect (Diffuse only):     48-byte (3 x uint4) ping-pong history
//   - Header uint4[0].x stores the last written lighting frame clock so cold starts,
//     camera cuts, toggles, and view resets automatically reject stale history.
// ============================================================================

static const float RELAX_MAX_COLOR        = 65000.0;
static const float RELAX_DIRECT_MAX_DIFF  = 32.0;
static const float RELAX_DIRECT_MAX_FAST  = 2.5;
static const float RELAX_INDIRECT_MAX_AGE = 24.0;
static const float RELAX_INDIRECT_FAST    = 5.0;

inline float3 relaxSanitize(float3 v) {
    bool3 bad = isnan(v) || isinf(v);
    float3 clean = select(bad, float3(0.0), v);
    return clamp(clean, float3(0.0), float3(RELAX_MAX_COLOR));
}

inline float relaxSanitizeScalar(float v) {
    if (isnan(v) || isinf(v)) return 0.0;
    return clamp(v, 0.0, RELAX_MAX_COLOR);
}

inline uint relaxPackSnorm2x16(float2 v) {
    int2 s = int2(round(clamp(v, float2(-1.0), float2(1.0)) * 32767.0));
    uint lo = uint(s.x) & 0xffffu;
    uint hi = uint(s.y) & 0xffffu;
    return lo | (hi << 16u);
}

inline float2 relaxUnpackSnorm2x16(uint packed) {
    int lo = int(packed << 16u) >> 16;
    int hi = int(packed) >> 16;
    return clamp(float2(float(lo), float(hi)) * (1.0 / 32767.0), float2(-1.0), float2(1.0));
}

inline float3 relaxDecodeNormal(uint packedOct) {
    float2 oct = relaxUnpackSnorm2x16(packedOct);
    float3 n = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * octSign(n.xy);
    return normalize(n);
}

inline float relaxRoughness(SurfaceMaterial mat) {
    return clamp(unpackHalf2x16(mat.albedoBRoughness).y, 0.04, 1.0);
}

inline bool relaxIsLeaf(Surface s, SurfaceMaterial mat) {
    return (s.sky < 0.0) || ((mat.flags & SURFACE_MAT_FLAG_FOLIAGE) != 0u);
}

// ----------------------------------------------------------------------------
// Direct ReLAX History Record (64 bytes = 4 x uint4 per pixel)
// ----------------------------------------------------------------------------

struct RelaxDirectHistory {
    float3 diffMain;
    float diffAge;
    float3 diffFast;
    float diffVar;
    float3 specMain;
    float specAge;
    float3 specFast;
    float specVar;
    float3 stabDiff;
    float roughness;
    float3 stabSpec;
    float stabAge;
    float3 normal;
    float depth;
    uint tag;
    uint flags;
};

inline RelaxDirectHistory loadRelaxDirectHistory(StructuredBuffer<uint4> buf, uint index) {
    uint base = 1u + 4u * index;
    uint4 w0 = buf[base];
    uint4 w1 = buf[base + 1u];
    uint4 w2 = buf[base + 2u];
    uint4 w3 = buf[base + 3u];
    float2 dRG = unpackHalf2x16(w0.x);
    float2 dBA = unpackHalf2x16(w0.y);
    float2 dfRG = unpackHalf2x16(w0.z);
    float2 dfBV = unpackHalf2x16(w0.w);
    float2 sRG = unpackHalf2x16(w1.x);
    float2 sBA = unpackHalf2x16(w1.y);
    float2 sfRG = unpackHalf2x16(w1.z);
    float2 sfBV = unpackHalf2x16(w1.w);
    float2 sdRG = unpackHalf2x16(w2.x);
    float2 sdBR = unpackHalf2x16(w2.y);
    float2 ssRG = unpackHalf2x16(w2.z);
    float2 ssBA = unpackHalf2x16(w2.w);

    RelaxDirectHistory h;
    h.diffMain = relaxSanitize(float3(dRG.x, dRG.y, dBA.x));
    h.diffAge = relaxSanitizeScalar(dBA.y);
    h.diffFast = relaxSanitize(float3(dfRG.x, dfRG.y, dfBV.x));
    h.diffVar = relaxSanitizeScalar(dfBV.y);
    h.specMain = relaxSanitize(float3(sRG.x, sRG.y, sBA.x));
    h.specAge = relaxSanitizeScalar(sBA.y);
    h.specFast = relaxSanitize(float3(sfRG.x, sfRG.y, sfBV.x));
    h.specVar = relaxSanitizeScalar(sfBV.y);
    h.stabDiff = relaxSanitize(float3(sdRG.x, sdRG.y, sdBR.x));
    h.roughness = clamp(sdBR.y, 0.04, 1.0);
    h.stabSpec = relaxSanitize(float3(ssRG.x, ssRG.y, ssBA.x));
    h.stabAge = relaxSanitizeScalar(ssBA.y);
    h.normal = relaxDecodeNormal(w3.x);
    h.depth = asfloat(w3.y);
    h.tag = w3.z;
    h.flags = w3.w;
    return h;
}

inline void storeRelaxDirectHistory(RWStructuredBuffer<uint4> buf, uint index, RelaxDirectHistory h, float2 normalOct) {
    uint base = 1u + 4u * index;
    float3 dm = relaxSanitize(h.diffMain);
    float3 df = relaxSanitize(h.diffFast);
    float3 sm = relaxSanitize(h.specMain);
    float3 sf = relaxSanitize(h.specFast);
    float3 sd = relaxSanitize(h.stabDiff);
    float3 ss = relaxSanitize(h.stabSpec);

    buf[base] = uint4(
        packHalf2x16(dm.rg),
        packHalf2x16(float2(dm.b, relaxSanitizeScalar(h.diffAge))),
        packHalf2x16(df.rg),
        packHalf2x16(float2(df.b, relaxSanitizeScalar(h.diffVar)))
    );
    buf[base + 1u] = uint4(
        packHalf2x16(sm.rg),
        packHalf2x16(float2(sm.b, relaxSanitizeScalar(h.specAge))),
        packHalf2x16(sf.rg),
        packHalf2x16(float2(sf.b, relaxSanitizeScalar(h.specVar)))
    );
    buf[base + 2u] = uint4(
        packHalf2x16(sd.rg),
        packHalf2x16(float2(sd.b, clamp(h.roughness, 0.04, 1.0))),
        packHalf2x16(ss.rg),
        packHalf2x16(float2(ss.b, relaxSanitizeScalar(h.stabAge)))
    );
    buf[base + 3u] = uint4(
        relaxPackSnorm2x16(normalOct),
        asuint(h.depth),
        h.tag,
        h.flags
    );
}

// ----------------------------------------------------------------------------
// Indirect ReLAX History Record (48 bytes = 3 x uint4 per pixel)
// ----------------------------------------------------------------------------

struct RelaxIndirectHistory {
    float3 diffMain;
    float diffAge;
    float3 diffFast;
    float diffVar;
    float3 stabDiff;
    float stabAge;
    float3 normal;
    float depth;
    uint tag;
    uint flags;
};

inline RelaxIndirectHistory loadRelaxIndirectHistory(StructuredBuffer<uint4> buf, uint index) {
    uint base = 1u + 3u * index;
    uint4 w0 = buf[base];
    uint4 w1 = buf[base + 1u];
    uint4 w2 = buf[base + 2u];
    float2 dRG = unpackHalf2x16(w0.x);
    float2 dBA = unpackHalf2x16(w0.y);
    float2 dfRG = unpackHalf2x16(w0.z);
    float2 dfBV = unpackHalf2x16(w0.w);
    float2 sdRG = unpackHalf2x16(w1.x);
    float2 sdBA = unpackHalf2x16(w1.y);

    RelaxIndirectHistory h;
    h.diffMain = relaxSanitize(float3(dRG.x, dRG.y, dBA.x));
    h.diffAge = relaxSanitizeScalar(dBA.y);
    h.diffFast = relaxSanitize(float3(dfRG.x, dfRG.y, dfBV.x));
    h.diffVar = relaxSanitizeScalar(dfBV.y);
    h.stabDiff = relaxSanitize(float3(sdRG.x, sdRG.y, sdBA.x));
    h.stabAge = relaxSanitizeScalar(sdBA.y);
    h.normal = relaxDecodeNormal(w1.z);
    h.depth = asfloat(w1.w);
    h.tag = w2.x;
    h.flags = w2.y;
    return h;
}

inline void storeRelaxIndirectHistory(RWStructuredBuffer<uint4> buf, uint index, RelaxIndirectHistory h, float2 normalOct) {
    uint base = 1u + 3u * index;
    float3 dm = relaxSanitize(h.diffMain);
    float3 df = relaxSanitize(h.diffFast);
    float3 sd = relaxSanitize(h.stabDiff);

    buf[base] = uint4(
        packHalf2x16(dm.rg),
        packHalf2x16(float2(dm.b, relaxSanitizeScalar(h.diffAge))),
        packHalf2x16(df.rg),
        packHalf2x16(float2(df.b, relaxSanitizeScalar(h.diffVar)))
    );
    buf[base + 1u] = uint4(
        packHalf2x16(sd.rg),
        packHalf2x16(float2(sd.b, relaxSanitizeScalar(h.stabAge))),
        relaxPackSnorm2x16(normalOct),
        asuint(h.depth)
    );
    buf[base + 2u] = uint4(h.tag, h.flags, 0u, 0u);
}

// ----------------------------------------------------------------------------
// Shared Geometry Edge-Stopping & Anti-Lag Functions
// ----------------------------------------------------------------------------

inline bool relaxHistoryFrameValid(uint prevFrame, uint curFrame) {
    return prevFrame != 0u && (curFrame - prevFrame) == 1u;
}

inline float relaxDiffGeomWeight(
    Surface a,
    Surface b,
    float3 na,
    float3 nb,
    bool leaf,
    float planeScale,
    float radialScale,
    float normalPower
) {
    float3 delta = b.point.xyz - a.point.xyz;
    if (leaf) {
        float radial = length(delta) / max(radialScale, 1e-4);
        if (radial > 3.5) return 0.0;
        float nw = pow(max(abs(dot(na, nb)), 0.25), 2.0);
        return nw * exp(-radial);
    }
    float nd = max(dot(na, nb), 0.0);
    if (nd < 0.50) return 0.0;
    float plane = abs(dot(delta, na)) / max(planeScale, 1e-4);
    float dist = length(delta) / max(radialScale, 1e-4);
    if (plane > 5.5 || dist > 5.5) return 0.0;
    return pow(nd, normalPower) * exp(-plane - 0.35 * dist);
}

inline float relaxSpecGeomWeight(
    Surface a,
    Surface b,
    float3 na,
    float3 nb,
    float roughA,
    float roughB,
    bool leaf,
    float planeScale,
    float radialScale
) {
    if (leaf) return 0.0;
    float nd = max(dot(na, nb), 0.0);
    if (nd < 0.65) return 0.0;
    float3 delta = b.point.xyz - a.point.xyz;
    float plane = abs(dot(delta, na)) / max(planeScale, 1e-4);
    float dist = length(delta) / max(radialScale, 1e-4);
    if (plane > 4.5 || dist > 4.5) return 0.0;
    float normalPow = lerp(128.0, 18.0, roughA);
    float roughSigma = 0.06 + 0.18 * roughA;
    float roughW = exp(-abs(roughA - roughB) / roughSigma);
    return pow(nd, normalPow) * exp(-plane - 0.35 * dist) * roughW;
}

// NRD ReLAX Fast-vs-Main Anti-Lag:
// Compares the responsive fast history against the converged main history normalized
// by expected Monte Carlo standard deviation. Stays near 0 under steady-state noise
// and smoothly ramps toward 1 during real light/shadow motion.
inline float relaxAntiLag(float fastLuma, float mainLuma, float mainVar) {
    float sigma = sqrt(max(mainVar, 0.0)) + 0.04 * max(fastLuma, mainLuma) + 0.018;
    float divergence = abs(fastLuma - mainLuma) / max(sigma, 1e-4);
    return smoothstep(1.10, 2.50, divergence);
}

// Responsive Direct-channel Anti-Lag with low floor (0.004) so moving shadows on dark/metallic
// receivers (e.g. specular 0.12 -> 0.00) trigger immediately without waiting for bright surfaces.
inline float relaxDirectAntiLag(float fastLuma, float mainLuma, float mainVar) {
    float sigma = sqrt(max(mainVar, 0.0)) + 0.05 * max(fastLuma, mainLuma) + 0.005;
    float divergence = abs(fastLuma - mainLuma) / max(sigma, 1e-4);
    return smoothstep(1.15, 2.35, divergence);
}

// Geometry-gated 5-tap spatial-vs-temporal shadow-step detector: activates only on continuous
// receivers (`effSamples >= 2.2`), scaling expected MC std dev by `rsqrt(effSamples)` so 1-px
// distant pillars stay untouched while moving shadows on floors/pedestals snap on Frame 1.
inline float relaxSpatialAntiLag(float spatialLuma, float mainLuma, float mainVar, float effSamples) {
    if (effSamples < 2.2) return 0.0;
    float invSqrtN = rsqrt(effSamples);
    float sigma = invSqrtN * sqrt(max(mainVar, 0.0)) + 0.07 * max(spatialLuma, mainLuma) + 0.005;
    float divergence = abs(spatialLuma - mainLuma) / max(sigma, 1e-4);
    return smoothstep(1.65, 2.75, divergence);
}
