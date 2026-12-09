#include "common/math.slang"
#include "common/motion.slang"

struct TemporalViewData {
    uint4 flags;        // extent, stationary camera, debug view
    float4 jitter;
    uint4 historyStamp; // color generation, initialized marker, reset on this frame
};

[[vk::binding(0, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(1, 0)]] Texture2D<float> depthImage;
[[vk::binding(2, 0)]] StructuredBuffer<TemporalViewData> temporalView;
[[vk::binding(3, 0)]] StructuredBuffer<float4> color;

inline float3 readColor(uint i) {
    return color[i].rgb;
}

inline uint pixelIndex(uint2 p) {
    return p.y * temporalView[0].flags.x + p.x;
}

// Ping-pong double-buffered temporal history eliminates the separate full-screen copy pass.
// Layout: uint4 metadata at slot 0 (bytes 0..15), followed by float4 samples[] at slot i + 1 (bytes 16 + 16*i).
[[vk::binding(4, 0)]] StructuredBuffer<uint4> historyData;
[[vk::binding(5, 0)]] StructuredBuffer<uint> tags;

#ifndef VISUALIZE
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> result;
inline void writeColor(uint i, float3 rgb) {
    result[i] = float4(rgb, 1.0);
}
#else
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> result;
inline void writeColor(uint i, float3 rgb) {
    result[i] = packUnorm4x8(float4(rgb.bgr, 1.0));
}
#endif

[[vk::binding(7, 0)]] RWStructuredBuffer<uint4> nextHistoryData;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> nextTags;

inline void storeNextHistory(uint2 xy, uint i, float3 storedRgb, MotionSample rawMotion) {
    float depth = depthImage.Load(int3(int2(xy), 0));
    uint motionFlags = rawMotion.flags;
    uint historyFlags = ((motionFlags & MOTION_REACTIVE) != 0u ? 1u : 0u) | (motionFlags & MOTION_WIND);
    nextHistoryData[i + 1u] = uint4(asuint(storedRgb), (asuint(depth) & ~3u) | historyFlags);
    nextTags[i] = rawMotion.currentTag;
    if (i == 0u) nextHistoryData[0] = uint4(temporalView[0].historyStamp.xyz, 0u);
}

inline float3 currentColor(uint2 xy) {
    uint4 flags = temporalView[0].flags;
    float2 p = float2(xy) + temporalView[0].jitter.xy;
    int2 a = int2(floor(p));
    int2 hi = int2(flags.xy) - 1;
    float2 t = frac(p);
    float3 colors[4];
    for (int i = 0; i < 4; ++i) {
        int2 tap = clamp(a + int2(i & 1, i >> 1), int2(0, 0), hi);
        colors[i] = readColor(pixelIndex(uint2(tap)));
    }
    return lerp(lerp(colors[0], colors[1], t.x), lerp(colors[2], colors[3], t.x), t.y);
}

inline float3 rgbToYcocg(float3 rgb) {
    float co = rgb.r - rgb.b;
    float t = rgb.b + 0.5 * co;
    float cg = rgb.g - t;
    float y = t + 0.5 * cg;
    return float3(y, co, cg);
}

inline float3 ycocgToRgb(float3 ycocg) {
    float t = ycocg.x - 0.5 * ycocg.z;
    float g = ycocg.z + t;
    float b = t - 0.5 * ycocg.y;
    float r = b + ycocg.y;
    return max(float3(r, g, b), float3(0.0));
}

// Reversible Reinhard tonemap compression (Brian Karis / UE4-UE5 standard TAA):
//   tm = rgb / (1 + luma(rgb))   <-->   rgb = tm / max(1 - luma(tm), 1e-3)
// Running 3x3 YCoCg variance clipping and temporal blending strictly in tonemapped space
// suppresses HDR fireflies symmetrically without dark-lock shadow trails on shadow exit.
inline float3 hdrToTonemap(float3 rgb) {
    float3 c = max(rgb, float3(0.0));
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    return c * rcp(1.0 + l);
}

inline float3 tonemapToHdr(float3 tm) {
    float3 c = max(tm, float3(0.0));
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    return c * rcp(max(1.0 - l, 1e-3));
}

inline float3 clipAabb(float3 aabbMin, float3 aabbMax, float3 center, float3 history) {
    float3 halfExtents = max(0.5 * (aabbMax - aabbMin), float3(1e-5));
    float3 offset = history - center;
    float3 unit = abs(offset / halfExtents);
    float maxUnit = max(unit.x, max(unit.y, unit.z));
    return maxUnit > 1.0 ? center + offset / maxUnit : history;
}

inline float3 sampleHistoryRgb(int2 coord, int2 hi) {
    uint2 tap = uint2(clamp(coord, int2(0, 0), hi));
    return asfloat(historyData[pixelIndex(tap) + 1u].xyz);
}

// 5-tap optimized Catmull-Rom bicubic filter (Jimenez / Karis) for crisp history resampling.
inline float3 sampleHistoryCatmullRom(float2 pos, int2 hi) {
    float2 tc = floor(pos);
    float2 f = pos - tc;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 t12 = w2 / max(w12, float2(1e-5));

    int2 p0 = int2(tc) - int2(1, 1);
    int2 p1 = int2(tc);
    int2 p2 = int2(tc) + int2(1, 1);
    int2 p3 = int2(tc) + int2(2, 2);

    float3 s10 = lerp(sampleHistoryRgb(int2(p1.x, p0.y), hi), sampleHistoryRgb(int2(p2.x, p0.y), hi), t12.x);
    float3 s01 = lerp(sampleHistoryRgb(int2(p0.x, p1.y), hi), sampleHistoryRgb(int2(p0.x, p2.y), hi), t12.y);
    float3 s11 = lerp(
        lerp(sampleHistoryRgb(int2(p1.x, p1.y), hi), sampleHistoryRgb(int2(p2.x, p1.y), hi), t12.x),
        lerp(sampleHistoryRgb(int2(p1.x, p2.y), hi), sampleHistoryRgb(int2(p2.x, p2.y), hi), t12.x),
        t12.y
    );
    float3 s31 = lerp(sampleHistoryRgb(int2(p3.x, p1.y), hi), sampleHistoryRgb(int2(p3.x, p2.y), hi), t12.y);
    float3 s13 = lerp(sampleHistoryRgb(int2(p1.x, p3.y), hi), sampleHistoryRgb(int2(p2.x, p3.y), hi), t12.x);

    float c10 = w12.x * w0.y;
    float c01 = w0.x * w12.y;
    float c11 = w12.x * w12.y;
    float c31 = w3.x * w12.y;
    float c13 = w12.x * w3.y;
    float norm = c10 + c01 + c11 + c31 + c13;
    return max((s10 * c10 + s01 * c01 + s11 * c11 + s31 * c31 + s13 * c13) / max(norm, 1e-5), float3(0.0));
}

inline float depthTolerance(float depth) {
    return max(0.000002, 0.06 * depth);
}

// Closest-depth (largest reverse-Z) 3x3 velocity dilation so moving foreground silhouettes
// properly reject stale static background history without cross-borrowing wind leaves.
inline MotionSample dilateMotion(uint2 xy, MotionSample center) {
    uint4 flags = temporalView[0].flags;
    int2 hi = int2(flags.xy) - 1;
    float depth = depthImage.Load(int3(int2(xy), 0));
    float nearest = depth;
    MotionSample front = center;
    bool centerWind = (center.flags & MOTION_WIND) != 0u;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) continue;
            uint2 p = uint2(clamp(int2(xy) + int2(x, y), int2(0, 0), hi));
            float z = depthImage.Load(int3(int2(p), 0));
            if (z <= nearest + 1e-6) continue;
            MotionSample candidate = motion[pixelIndex(p)];
            if (candidate.previousDepth < 0.0) continue;
            bool sameEntity = candidate.currentTag == center.currentTag && candidate.previousTag == center.previousTag;
            bool movingForeground = (candidate.flags & MOTION_TRACKED) != 0u
                && dot(candidate.offset, candidate.offset) > 0.04;
            if (!sameEntity && (!movingForeground || centerWind)) continue;
            nearest = z;
            front = candidate;
        }
    }
    return front;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint4 flags = temporalView[0].flags;
    uint4 historyStamp = temporalView[0].historyStamp;
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= flags.xy)) return;
    int2 hi = int2(flags.xy) - 1;
    uint i = pixelIndex(xy);
    MotionSample rawMotion = motion[i];
    MotionSample sampleValue = rawMotion;
    float3 unavailable = float3(1.0, 0.05, 0.65);
    bool debug = flags.w == 2u;
    float3 rawCurrent = readColor(i);
    float3 current = debug ? currentColor(xy) : rawCurrent;
    float3 fallback = debug ? unavailable : currentColor(xy);
    uint4 metadata = historyData[0];
    if (sampleValue.previousDepth < 0.0 || historyStamp.w != 0u || any(metadata.xyz != historyStamp.xyz)) {
        writeColor(i, fallback);
        storeNextHistory(xy, i, debug ? rawCurrent : fallback, rawMotion);
        return;
    }
    if (!debug) sampleValue = dilateMotion(xy, sampleValue);

    // History color lives in unjittered display pixel space; previous tags and depth were captured
    // at the previous frame's jittered sample positions (`old + jitter_delta`).
    float2 old = float2(xy) + sampleValue.offset;
    if (any(old < float2(-0.5)) || any(old > float2(flags.xy) - 0.5)) {
        writeColor(i, fallback);
        storeNextHistory(xy, i, debug ? rawCurrent : fallback, rawMotion);
        return;
    }
    float2 oldJittered = old + temporalView[0].jitter.zw;

    float tolerance = depthTolerance(sampleValue.previousDepth);
    float reactiveWeight = motionReactiveWeight(sampleValue.flags);
    bool reactive = reactiveWeight > 0.25;
    bool tracked = (sampleValue.flags & MOTION_TRACKED) != 0u;
    bool wind = (sampleValue.flags & MOTION_WIND) != 0u;
    float velocity = length(sampleValue.offset);
    // On stationary cameras (`flags.z != 0`), subpixel Halton jitter across thin foliage cards
    // or fine fluted geometry produces depth steps without real motion; preserve high confidence
    // when velocity ~ 0 so TAA supersamples subpixel N.L / specular cleanly (moving objects and
    // moving cameras always fall back cleanly via velocity > 0 or flags.z == 0).
    float slowWind = flags.z != 0u ? 0.90 * (1.0 - smoothstep(0.25, 1.1, velocity)) : 0.0;

    // Validate surface correspondence in previous jittered tag/depth space (`oldJittered`)
    // using `oldJittered`'s own bilinear weights `jt = frac(oldJittered)` — never pair `jitterBase`
    // with `frac(old)` (which previously checked `(xy-1)` with weight 1.0 on 75% of static frames!).
    int2 jitterBase = int2(floor(oldJittered));
    float2 jt = frac(oldJittered);
    float exactMatchWeight = 0.0;
    float softMatchWeight = 0.0;
    float reactiveWeighted = 0.0;
    uint coherentTaps = 0u;
    bool anyChangedRep = false;
    bool stationarySelfMatch = false;

    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            uint2 tagTap = uint2(clamp(jitterBase + int2(x, y), int2(0, 0), hi));
            uint tagIndex = pixelIndex(tagTap);
            uint tag = tags[tagIndex];
            uint depthBits = historyData[tagIndex + 1u].w;
            bool wasReactive = (depthBits & 1u) != 0u;
            bool wasWind = (depthBits & MOTION_WIND) != 0u;
            float oldDepth = asfloat(depthBits & ~3u);
            bool same = tag == sampleValue.previousTag;
            bool changedRepresentation = !same && (tag >> 2u) == (sampleValue.previousTag >> 2u);
            float jw = (x == 0 ? 1.0 - jt.x : jt.x) * (y == 0 ? 1.0 - jt.y : jt.y);
            bool depthMatch = abs(oldDepth - sampleValue.previousDepth) <= tolerance;
            float tapConf = 0.0;
            if (same && depthMatch) {
                coherentTaps += 1u;
                tapConf = 1.0;
                exactMatchWeight += jw;
                if (all(tagTap == xy) && velocity <= 1e-4) stationarySelfMatch = true;
            } else if (!debug) {
                if (changedRepresentation) {
                    anyChangedRep = true;
                } else if ((wind && (!wasReactive || wasWind)) || (!tracked && wasWind)) {
                    tapConf = slowWind;
                } else if (flags.z != 0u && !tracked && !reactive && !wasReactive) {
                    tapConf = 0.92;
                }
            }
            if (tapConf > 0.0) {
                float rScale = 1.0;
                if (!debug && (reactive || wasReactive)) {
                    rScale = (tracked || !reactive)
                        ? lerp(1.0, 0.72, reactiveWeight)
                        : lerp(0.5, 0.14, reactiveWeight);
                }
                softMatchWeight += jw * tapConf;
                reactiveWeighted += jw * tapConf * rScale;
            }
        }
    }

    float confidence = 0.0;
    bool exactMatch = false;
    if (debug) {
        confidence = exactMatchWeight;
        exactMatch = exactMatchWeight > 1e-5;
    } else if (stationarySelfMatch || exactMatchWeight >= 0.08) {
        exactMatch = true;
        confidence = softMatchWeight > 1e-5 ? (reactiveWeighted / softMatchWeight) : 1.0;
    } else if (!anyChangedRep && softMatchWeight > 1e-5) {
        confidence = reactiveWeighted;
    }
    if (confidence <= 1e-5) {
        writeColor(i, fallback);
        storeNextHistory(xy, i, debug ? rawCurrent : fallback, rawMotion);
        return;
    }

    // Sample unjittered history color at `old` using `old`'s own coordinates/weights.
    int2 base = int2(floor(old));
    float2 t = frac(old);
    float3 reprojected;
    if (!debug && coherentTaps == 4u && velocity > 0.05) {
        reprojected = sampleHistoryCatmullRom(old, hi);
    } else if (velocity <= 1e-4) {
        reprojected = sampleHistoryRgb(base, hi);
    } else {
        float3 c00 = sampleHistoryRgb(base + int2(0, 0), hi);
        float3 c10 = sampleHistoryRgb(base + int2(1, 0), hi);
        float3 c01 = sampleHistoryRgb(base + int2(0, 1), hi);
        float3 c11 = sampleHistoryRgb(base + int2(1, 1), hi);
        reprojected = lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);
    }
    if (debug) {
        float3 difference = abs(current - reprojected);
        float error = max(difference.r, max(difference.g, difference.b));
        writeColor(i, float3(1.0, 0.55, 0.10) * clamp(error * 4.0, 0.0, 1.0));
        storeNextHistory(xy, i, rawCurrent, rawMotion);
        return;
    }

    // Reversible Reinhard tonemap-space YCoCg variance clipping (suppresses fireflies & ghosting
    // symmetrically across bright highlights and moving shadow entry/exit).
    float centerDepth = depthImage.Load(int3(int2(xy), 0));
    float centerDepthTol = depthTolerance(centerDepth);
    bool geomSmooth = exactMatch && coherentTaps == 4u && !wind && !tracked && !reactive;
    float centerLightReactive = saturate(1.0 - color[i].a);
    float neighborLightReactive = 0.0;
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    float3 boxMin = float3(1e9);
    float3 boxMax = float3(-1e9);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            uint2 tap = uint2(clamp(int2(xy) + int2(x, y), int2(0, 0), hi));
            uint tapIdx = pixelIndex(tap);
            if (geomSmooth && (x == 0 || y == 0) && (x != 0 || y != 0)) {
                float tapDepth = depthImage.Load(int3(int2(tap), 0));
                if (abs(tapDepth - centerDepth) > centerDepthTol) {
                    geomSmooth = false;
                }
            }
            float4 tapSample = color[tapIdx];
            if (x != 0 || y != 0) {
                neighborLightReactive = max(neighborLightReactive, saturate(1.0 - tapSample.a));
            }
            float3 yco = rgbToYcocg(hdrToTonemap(tapSample.rgb));
            m1 += yco;
            m2 += yco * yco;
            boxMin = min(boxMin, yco);
            boxMax = max(boxMax, yco);
        }
    }
    float3 mean = m1 * (1.0 / 9.0);
    float3 sigma = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, float3(0.0)));
    float3 tmCurrent = hdrToTonemap(current);
    float3 curYco = rgbToYcocg(tmCurrent);
    float3 reprojYco = rgbToYcocg(hdrToTonemap(reprojected));
    float dCur = reprojYco.x - curYco.x;
    float dMean = reprojYco.x - mean.x;
    float curTmDiff = abs(dCur);
    float meanTmDiff = abs(dMean);
    float meanSigmaDiff = meanTmDiff / max(sigma.x, 0.015);
    // Combine unified NRD SIGMA + ReLAX lighting-transition mask with coherent tonemap-space
    // luminance shift detection. On continuous surfaces, dilate by 1 px so moving shadow penumbra
    // fringes clear in 1 frame while static subpixel silhouettes, pillars, and foliage stay steady.
    float relaxReactive = geomSmooth
        ? max(centerLightReactive, 0.75 * neighborLightReactive)
        : (wind ? 0.0 : centerLightReactive);
    float lumaChange = (geomSmooth && dCur * dMean > 0.0)
        ? smoothstep(0.07, 0.18, min(curTmDiff, meanTmDiff))
            * smoothstep(1.15, 2.10, meanSigmaDiff)
        : 0.0;
    float lightingChange = max(lumaChange, relaxReactive);

    // Preserve subpixel coverage when surface and view barely move; react promptly on particles/SSR/shadows.
    float stable = (flags.z != 0u && (wind || (!tracked && !reactive)))
        ? 1.0 - smoothstep(0.25, 1.0, velocity) : 0.0;
    float steadyStable = stable * (1.0 - lightingChange);
    float gamma = lerp(1.25, 0.85, max(reactiveWeight, smoothstep(0.5, 4.0, velocity)));
    if ((exactMatch || flags.z != 0u) && steadyStable > 0.5) {
        // Widen stationary variance clipping toward the 3x3 AABB [boxMin, boxMax] so converged
        // super-sampled subpixel edges (including analytic sun N.L on foliage & fluted pillars)
        // do not oscillate across Halton jitter phases.
        gamma = lerp(gamma, 2.5, steadyStable);
    }
    gamma = lerp(gamma, 0.55, lightingChange);
    float3 clipMin = max(boxMin, mean - gamma * sigma);
    float3 clipMax = min(boxMax, mean + gamma * sigma);
    float3 tmClipped = ycocgToRgb(clipAabb(clipMin, clipMax, mean, reprojYco));

    float baseBlend = lerp(0.88, 0.94, steadyStable) * confidence / (1.0 + 0.05 * max(velocity - 1.0, 0.0));
    baseBlend = lerp(baseBlend, min(baseBlend, 0.12), lightingChange);
    float blend = baseBlend * (1.0 - 0.72 * reactiveWeight);
    float3 resolved = tonemapToHdr(lerp(tmCurrent, tmClipped, blend));
    writeColor(i, resolved);
    storeNextHistory(xy, i, resolved, rawMotion);
}
