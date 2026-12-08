#pragma once
#include "common/math.slang"

// ============================================================================
// Standalone NVIDIA RTXDI-Style ReSTIR Mathematical Library
//   - PCG/Hash PRNG & stratified area/solid-angle sampling maps
//   - O(1) Vose Power Alias Table proposal sampling
//   - 32-byte DiReservoir with packed light sample coordinates (u, v)
//   - 16-byte SurfaceMaterial thin-GBuffer encoding
//   - Balance Heuristic Temporal MIS & Bitterli (2022) Pairwise Spatial MIS
// ============================================================================

static const uint RTXDI_LIGHT_VALID_BIT        = 0x80000000u;
static const uint RTXDI_LIGHT_INDEX_MASK       = 0x7fffffffu;
static const uint RTXDI_RESERVOIR_VIS_VERIFIED   = 1u << 0u;
static const uint RTXDI_RESERVOIR_FROM_CANONICAL = 1u << 1u;
static const uint SURFACE_MAT_FLAG_FOLIAGE     = 1u << 0u;
static const uint SURFACE_MAT_FLAG_EMITTER     = 1u << 1u;
static const float RTXDI_PI                    = 3.14159265359;
static const float RTXDI_INV_PI                = 0.31830988618;
static const float RTXDI_TAU                   = 6.28318530718;

// 32-byte (2 x uint4) NVIDIA RTXDI direct-lighting reservoir storing exact light sample (u, v).
struct DiReservoir {
    uint lightData;  // bit 31 = valid flag, bits 0..30 = light index
    uint uvData;     // packUnorm2x16(sampleUv) in [0, 1]^2 on the emitter surface / solid angle
    float weightSum; // running RIS weight sum during streaming; finalized unbiased contribution weight `W` after finalize
    float targetPdf; // target PDF p_hat(x, y) evaluated at the owning surface
    float M;         // confidence weight (effective sample count), clamped <= M_max
    uint flags;      // RTXDI_RESERVOIR_VIS_VERIFIED, etc.
    uint reserved0;
    uint reserved1;
};

// 16-byte packed thin-GBuffer material record written once by restir_surface.comp.
struct SurfaceMaterial {
    uint albedoRG;         // packHalf2x16(albedo.rg)
    uint albedoBRoughness; // packHalf2x16(float2(albedo.b, roughness))
    uint metalTrans;       // packHalf2x16(float2(metallic, transmission))
    uint flags;            // SURFACE_MAT_FLAG_*
};

inline SurfaceMaterial packSurfaceMaterial(
    float3 albedo,
    float metallic,
    float roughness,
    float transmission,
    bool leaf,
    bool emitter
) {
    SurfaceMaterial m;
    float3 a = clamp(albedo, float3(0.0), float3(16.0));
    m.albedoRG = packHalf2x16(a.rg);
    m.albedoBRoughness = packHalf2x16(float2(a.b, clamp(roughness, 0.04, 1.0)));
    m.metalTrans = packHalf2x16(float2(saturate(metallic), saturate(transmission)));
    m.flags = (leaf ? SURFACE_MAT_FLAG_FOLIAGE : 0u) | (emitter ? SURFACE_MAT_FLAG_EMITTER : 0u);
    return m;
}

inline void unpackSurfaceMaterial(
    SurfaceMaterial m,
    out float3 albedo,
    out float metallic,
    out float roughness,
    out float transmission,
    out bool leaf
) {
    float2 rg = unpackHalf2x16(m.albedoRG);
    float2 br = unpackHalf2x16(m.albedoBRoughness);
    float2 mt = unpackHalf2x16(m.metalTrans);
    albedo = float3(rg.x, rg.y, br.x);
    roughness = clamp(br.y, 0.06, 1.0);
    metallic = saturate(mt.x);
    transmission = saturate(mt.y);
    leaf = (m.flags & SURFACE_MAT_FLAG_FOLIAGE) != 0u;
}

// ----------------------------------------------------------------------------
// PRNG & Stratified Geometry Sampling Maps
// ----------------------------------------------------------------------------

inline uint rtxdiHash(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

inline float rtxdiRand(inout uint seed) {
    seed = rtxdiHash(seed + 0x9e3779b9u);
    return float(seed >> 8u) * (1.0 / 16777216.0);
}

inline float2 rtxdiRand2(inout uint seed) {
    return float2(rtxdiRand(seed), rtxdiRand(seed));
}

inline void rtxdiMakeBasis(float3 axis, out float3 u, out float3 v) {
    float3 ref = abs(axis.y) < 0.98 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    u = normalize(cross(ref, axis));
    v = cross(axis, u);
}

// Shirley-Chiu area-preserving concentric map from [0, 1]^2 to unit disk.
inline float2 rtxdiConcentricDisk(float2 u) {
    float2 s = u * 2.0 - 1.0;
    if (s.x == 0.0 && s.y == 0.0) return float2(0.0);
    float r, theta;
    if (abs(s.x) > abs(s.y)) {
        r = s.x;
        theta = (RTXDI_PI * 0.25) * (s.y / s.x);
    } else {
        r = s.y;
        theta = (RTXDI_PI * 0.5) - (RTXDI_PI * 0.25) * (s.x / s.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// Malley cosine-weighted hemisphere direction in local tangent frame (z = normal).
inline float3 rtxdiCosineHemisphere(float2 u) {
    float2 d = rtxdiConcentricDisk(u);
    float z = sqrt(max(0.0, 1.0 - dot(d, d)));
    return float3(d.x, d.y, z);
}

// Uniform solid-angle sample within a spherical cap of half-angle sinRadius = sin(theta_max).
inline float3 rtxdiSphericalCap(float2 u, float sinRadius, float3 axis) {
    float3 tU, tV;
    rtxdiMakeBasis(axis, tU, tV);
    float sin2 = saturate(sinRadius * sinRadius);
    float height = sin2 / (1.0 + sqrt(max(0.0, 1.0 - sin2)));
    float h = height * u.x;
    float phi = RTXDI_TAU * u.y;
    float sinTheta = sqrt(max(0.0, h * (2.0 - h)));
    return normalize(axis * (1.0 - h) + sinTheta * (cos(phi) * tU + sin(phi) * tV));
}

// ----------------------------------------------------------------------------
// O(1) Vose Power Alias Table Proposal Sampling
// Buffer layout: uint4[0] = (count, 0, totalWeightBits, invTotalWeightBits),
//                uint4[1 + i] = (thresholdBits, aliasIndex, pdfBits, 0).
// ----------------------------------------------------------------------------

inline bool rtxdiSampleAliasTable(
    StructuredBuffer<uint4> aliasTable,
    uint fallbackCount,
    float u1,
    float u2,
    out uint lightIndex,
    out float sourcePdf
) {
    uint count = aliasTable[0].x;
    uint flags = aliasTable[0].y;
    if (flags != 0u) {
        lightIndex = 0u;
        sourcePdf = 0.0;
        return false;
    }
    if (count == 0u) {
        if (fallbackCount == 0u) {
            lightIndex = 0u;
            sourcePdf = 0.0;
            return false;
        }
        lightIndex = min(uint(u1 * float(fallbackCount)), fallbackCount - 1u);
        sourcePdf = 1.0 / float(fallbackCount);
        return true;
    }
    uint idx = min(uint(u1 * float(count)), count - 1u);
    uint4 entry = aliasTable[1u + idx];
    float threshold = asfloat(entry.x);
    uint picked = u2 < threshold ? idx : entry.y;
    lightIndex = picked;
    sourcePdf = asfloat(aliasTable[1u + picked].z);
    return sourcePdf > 0.0;
}

// ----------------------------------------------------------------------------
// DiReservoir Primitives
// ----------------------------------------------------------------------------

inline DiReservoir rtxdiEmptyReservoir() {
    DiReservoir r;
    r.lightData = 0u;
    r.uvData = 0u;
    r.weightSum = 0.0;
    r.targetPdf = 0.0;
    r.M = 0.0;
    r.flags = 0u;
    r.reserved0 = 0u;
    r.reserved1 = 0u;
    return r;
}

inline bool rtxdiIsValid(DiReservoir r) {
    return (r.lightData & RTXDI_LIGHT_VALID_BIT) != 0u && r.weightSum > 0.0 && r.targetPdf > 0.0 && r.M > 0.0;
}

inline uint rtxdiLightIndex(DiReservoir r) {
    return r.lightData & RTXDI_LIGHT_INDEX_MASK;
}

inline float2 rtxdiSampleUv(DiReservoir r) {
    return unpackUnorm2x16(r.uvData);
}

inline void rtxdiStreamSample(
    inout DiReservoir r,
    uint lightIndex,
    float2 sampleUv,
    float targetPdf,
    float risWeight,
    float confidence,
    inout uint seed
) {
    r.M += confidence;
    if (risWeight <= 0.0 || isnan(risWeight) || isinf(risWeight)) return;
    r.weightSum += risWeight;
    if (rtxdiRand(seed) * r.weightSum < risWeight) {
        r.lightData = RTXDI_LIGHT_VALID_BIT | (lightIndex & RTXDI_LIGHT_INDEX_MASK);
        r.uvData = packUnorm2x16(saturate(sampleUv));
        r.targetPdf = targetPdf;
        r.flags &= ~RTXDI_RESERVOIR_FROM_CANONICAL;
    }
}

// Convert running RIS weightSum into finalized unbiased contribution weight `W`.
inline void rtxdiFinalizeReservoir(inout DiReservoir r, float normNumerator, float normDenominator) {
    float denom = r.targetPdf * normDenominator;
    if (denom > 0.0 && (r.lightData & RTXDI_LIGHT_VALID_BIT) != 0u) {
        r.weightSum = (r.weightSum * normNumerator) / denom;
    } else {
        r.weightSum = 0.0;
        r.targetPdf = 0.0;
        r.lightData = 0u;
    }
}

inline DiReservoir rtxdiClampM(DiReservoir r, float maxM) {
    r.M = min(r.M, maxM);
    return r;
}

// ----------------------------------------------------------------------------
// Balance Heuristic Temporal Resampling (Exact 2-Reservoir Unbiased MIS)
// ----------------------------------------------------------------------------

inline DiReservoir rtxdiCombineTemporal(
    DiReservoir current,
    DiReservoir previous,
    float targetPrevAtCurrent,
    float targetCurrAtPrevious,
    float maxHistoryM,
    inout uint seed
) {
    DiReservoir prev = rtxdiClampM(previous, maxHistoryM);
    float cCurr = max(current.M, 0.0);
    float cPrev = max(prev.M, 0.0);
    if (cPrev <= 0.0) return current;
    if (cCurr <= 0.0) {
        DiReservoir outR = prev;
        outR.targetPdf = targetPrevAtCurrent;
        if (targetPrevAtCurrent <= 0.0) {
            outR.weightSum = 0.0;
            outR.lightData = 0u;
        }
        return outR;
    }

    DiReservoir combined = rtxdiEmptyReservoir();

    // Canonical (current) sample with exact 2-sample balance heuristic MIS weight:
    //   m_curr(y_c) = (c_c * p_c(y_c)) / (c_c * p_c(y_c) + c_p * p_p(y_c))
    if (rtxdiIsValid(current)) {
        float num = cCurr * current.targetPdf;
        float den = num + cPrev * max(targetCurrAtPrevious, 0.0);
        float misCurr = den > 0.0 ? (num / den) : 0.0;
        float risW = misCurr * current.targetPdf * current.weightSum;
        rtxdiStreamSample(combined, rtxdiLightIndex(current), rtxdiSampleUv(current), current.targetPdf, risW, cCurr, seed);
    } else {
        combined.M += cCurr;
    }

    // Temporal (previous) sample with exact 2-sample balance heuristic MIS weight:
    //   m_prev(y_p) = (c_p * p_p(y_p)) / (c_p * p_p(y_p) + c_c * p_c(y_p))
    if (rtxdiIsValid(prev) && targetPrevAtCurrent > 0.0) {
        float num = cPrev * prev.targetPdf;
        float den = num + cCurr * targetPrevAtCurrent;
        float misPrev = den > 0.0 ? (num / den) : 0.0;
        float risW = misPrev * targetPrevAtCurrent * prev.weightSum;
        rtxdiStreamSample(combined, rtxdiLightIndex(prev), rtxdiSampleUv(prev), targetPrevAtCurrent, risW, cPrev, seed);
    } else {
        combined.M += cPrev;
    }

    // MIS weights already sum identically to 1.0 -> normalization denominator is simply `targetPdf` (1.0).
    rtxdiFinalizeReservoir(combined, 1.0, 1.0);
    return combined;
}

// ----------------------------------------------------------------------------
// Bitterli (2022) / NVIDIA RTXDI Pairwise MIS Spatial Resampling
// Guarantees exact partition of unity m_canon(y) + sum_i m_i(y) == 1.0 in O(K).
// ----------------------------------------------------------------------------

struct RtxdiPairwiseState {
    DiReservoir output;
    float canonicalMisWeight;
    float canonicalM;
    float neighborsM;
};

inline RtxdiPairwiseState rtxdiPairwiseInit(DiReservoir canonical, float totalNeighborsM) {
    RtxdiPairwiseState st;
    st.output = rtxdiEmptyReservoir();
    st.canonicalM = max(canonical.M, 0.0);
    st.neighborsM = max(totalNeighborsM, 0.0);
    float totalM = st.canonicalM + st.neighborsM;
    st.canonicalMisWeight = totalM > 0.0 ? (st.canonicalM / totalM) : 1.0;
    return st;
}

inline void rtxdiPairwiseAddNeighbor(
    inout RtxdiPairwiseState st,
    DiReservoir canonical,
    DiReservoir neighbor,
    float neighborTargetAtCanonical,
    float canonicalTargetAtNeighbor,
    inout uint seed
) {
    float cI = max(neighbor.M, 0.0);
    float totalM = st.canonicalM + st.neighborsM;
    if (cI <= 0.0 || totalM <= 0.0) return;

    float fracI = cI / totalM;

    // Accumulate canonical's pairwise defensive share for this neighbor:
    if (rtxdiIsValid(canonical)) {
        float numC = st.canonicalM * canonical.targetPdf;
        float denC = st.neighborsM * max(canonicalTargetAtNeighbor, 0.0) + numC;
        st.canonicalMisWeight += denC > 0.0 ? (fracI * (numC / denC)) : 0.0;
    }

    // Stream neighbor's sample weighted by its pairwise MIS share:
    if (rtxdiIsValid(neighbor) && neighborTargetAtCanonical > 0.0) {
        float numN = st.neighborsM * neighbor.targetPdf;
        float denN = numN + st.canonicalM * neighborTargetAtCanonical;
        float misN = denN > 0.0 ? (fracI * (numN / denN)) : 0.0;
        float risW = misN * neighborTargetAtCanonical * neighbor.weightSum;
        rtxdiStreamSample(
            st.output,
            rtxdiLightIndex(neighbor),
            rtxdiSampleUv(neighbor),
            neighborTargetAtCanonical,
            risW,
            cI,
            seed
        );
    } else {
        st.output.M += cI;
    }
}

inline DiReservoir rtxdiPairwiseFinalize(
    inout RtxdiPairwiseState st,
    DiReservoir canonical,
    float maxOutputM,
    inout uint seed
) {
    if (rtxdiIsValid(canonical)) {
        float risW = st.canonicalMisWeight * canonical.targetPdf * canonical.weightSum;
        st.output.M += st.canonicalM;
        if (risW > 0.0 && !isnan(risW) && !isinf(risW)) {
            st.output.weightSum += risW;
            if (rtxdiRand(seed) * st.output.weightSum < risW) {
                st.output.lightData = RTXDI_LIGHT_VALID_BIT | (rtxdiLightIndex(canonical) & RTXDI_LIGHT_INDEX_MASK);
                st.output.uvData = packUnorm2x16(saturate(rtxdiSampleUv(canonical)));
                st.output.targetPdf = canonical.targetPdf;
                st.output.flags = canonical.flags | RTXDI_RESERVOIR_FROM_CANONICAL;
            }
        }
    } else {
        st.output.M += st.canonicalM;
    }
    rtxdiFinalizeReservoir(st.output, 1.0, 1.0);
    st.output.M = min(st.output.M, maxOutputM);
    return st.output;
}
