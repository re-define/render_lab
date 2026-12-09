#pragma once

#ifdef INITIAL_VISIBILITY
// Pass 2 (NVIDIA RTXDI 2-Ray Initial Visibility Discard — Ray #1):
// Traces 1 shadow ray per initial candidate BEFORE temporal and spatial reuse.
// Occluded candidates are immediately discarded (weightSum = 0, lightData = 0) while
// preserving M = 1.0 (this frame's single unbiased visibility trial), preventing
// wall-occluded bright lights from poisoning temporal history or spatial neighbors.
inline void evaluateInitialVisibility(uint2 xy) {
    uint i = indexAt(xy);
    Surface s = surfaces[i];
    DiReservoir r = selected[i];
    uint lightCount = restirCfg.options.y;
    if (s.id != 0u && lightCount != 0u && rtxdiIsValid(r)) {
        uint light = rtxdiLightIndex(r);
        bool keep = false;
        if (light < lightCount) {
            SurfaceMaterial mat = surfaceMaterials[i];
            float3 camEye = restirCfg.cameraEye.xyz;
            float rayBias = 0.012 + 0.0005 * max(s.point.w, 0.0);
            RtxdiLightEval ev = rtxdiEvaluateSample(s, mat, light, rtxdiSampleUv(r), camEye, rayBias);
            if (ev.valid) {
                keep = ev.rayDist < 0.003 || !rayOccluded(ev.rayOrigin, ev.rayDir, ev.rayDist);
            }
        }
        if (keep) {
            r.flags |= RTXDI_RESERVOIR_VIS_VERIFIED;
        } else {
            r.weightSum = 0.0;
            r.targetPdf = 0.0;
            r.lightData = 0u;
            r.flags = 0u;
        }
    }
    verifiedOut[i] = r;
}
#else
// Pass 5 (NVIDIA RTXDI 2-Ray Final Shading — Ray #2):
// Evaluates visibility and dual-lobe (demodulated Diffuse + GGX Specular) direct radiance
// using the exact light sample (u, v) selected by spatial resampling.
// Occlusion encoding in raw[i].moments.w:
//   >= 0.0 : visible (specular luma)
//   -1.0   : occluded sample borrowed from spatial neighbor (leave canonical R_temp untouched)
//   -2.0   : occluded canonical R_temp sample (dynamic occluder invalidated cached history -> reset)
inline void evaluateShadow(uint2 xy) {
    uint i = indexAt(xy);
    uint seed = rtxdiHash(i ^ rtxdiHash(restirHistoryFrame().x + 70759u));
    Surface s = surfaces[i];
    float3 diffuse = float3(0.0);
    float3 specular = float3(0.0);
    float2 sunSample = float2(1.0, -1.0);
    bool occludedSample = false;
    bool occludedCanonical = false;

    uint lightCount = restirCfg.options.y;
    if (s.id != 0u && lightCount != 0u) {
        SurfaceMaterial mat = surfaceMaterials[i];
        float3 camEye = restirCfg.cameraEye.xyz;
        float rayBias = 0.012 + 0.0005 * max(s.point.w, 0.0);
        float vsmSunVis = restirHasSunShadowMask() ? saturate(sunShadowMask[i]) : 1.0;

        if (restirCfg.options.x == 0u) {
            // Unbiased 1-spp uniform baseline (for variance / convergence benchmarking).
            uint light = min(uint(rtxdiRand(seed) * float(lightCount)), lightCount - 1u);
            float2 uv = rtxdiRand2(seed);
            RtxdiLightEval ev = rtxdiEvaluateSample(s, mat, light, uv, camEye, rayBias);
            if (ev.valid) {
                SceneLight lInfo = sceneLightAt(light);
                float maskVis = (sceneLightKind(lInfo) == LIGHT_KIND_DIRECTIONAL && lInfo.radiance.w < 0.5) ? vsmSunVis : 1.0;
                if (maskVis > 0.001) {
                    bool vis = ev.rayDist < 0.003 || !rayOccluded(ev.rayOrigin, ev.rayDir, ev.rayDist);
                    if (vis) {
                        diffuse = ev.diffuse * (float(lightCount) * maskVis);
                        specular = ev.specular * (float(lightCount) * maskVis);
                    }
                }
            }
        } else if (restirCfg.options.x == 3u) {
            // Deterministic stratified ground-truth reference (matches exact same dual-lobe integrator!).
            seed = rtxdiHash(i + 20947u);
            uint strata = min(lightCount, restirCfg.options.w);
            uint areaSubsamples = 8u;
            for (uint j = 0u; j < strata; ++j) {
                uint lo = j * lightCount / strata;
                uint hi = (j + 1u) * lightCount / strata;
                uint light = lo + min(uint(rtxdiRand(seed) * float(hi - lo)), hi - lo - 1u);
                SceneLight lInfo = sceneLightAt(light);
                float maskVis = (sceneLightKind(lInfo) == LIGHT_KIND_DIRECTIONAL && lInfo.radiance.w < 0.5) ? vsmSunVis : 1.0;
                if (maskVis <= 0.001) continue;
                float weight = float(hi - lo) * maskVis / float(areaSubsamples);
                float offU = rtxdiRand(seed);
                float offV = rtxdiRand(seed);
                for (uint sub = 0u; sub < areaSubsamples; ++sub) {
                    float2 uv = float2(
                        frac(offU + (float(sub) + 0.5) / float(areaSubsamples)),
                        frac(offV + float(sub) * 0.61803399)
                    );
                    RtxdiLightEval ev = rtxdiEvaluateSample(s, mat, light, uv, camEye, rayBias);
                    if (ev.valid && (ev.rayDist < 0.003 || !rayOccluded(ev.rayOrigin, ev.rayDir, ev.rayDist))) {
                        diffuse += ev.diffuse * weight;
                        specular += ev.specular * weight;
                    }
                }
            }
        } else {
            // RIS (mode 1) or NVIDIA RTXDI ReSTIR DI (mode 2):
            //   1. Trace 1 ray to the spatially resampled local-light reservoir (light, uv).
            //   2. Evaluate split infinite directional lights (primary sun + optional secondary sky
            //      fill) deterministically with scrambled R2 disk rays (0 rays on backfacing or
            //      VSM-occluded pixels), eliminating both sun-vs-local competition and extreme
            //      flux-imbalance weight spikes from dim directional sky fills.
            int sunIdx = restirPrimarySunIndex();
            int secIdx = restirSecondaryDirIndex();
            DiReservoir r = selected[i];
            if (rtxdiIsValid(r)) {
                uint light = rtxdiLightIndex(r);
                if (light < lightCount && !restirIsSplitLight(light)) {
                    RtxdiLightEval ev = rtxdiEvaluateSample(s, mat, light, rtxdiSampleUv(r), camEye, rayBias);
                    if (ev.valid) {
                        bool vis = ev.rayDist < 0.003 || !rayOccluded(ev.rayOrigin, ev.rayDir, ev.rayDist);
                        if (vis) {
                            // Scale firefly guard with lightCount so 16k-light benchmarks remain unbiased
                            // while small authored scenes cannot explode from grazing/edge outliers.
                            float maxW = max(float(lightCount) * 16.0, 256.0);
                            float w = min(r.weightSum, maxW);
                            if (sunIdx < 0) {
                                SceneLight lInfo = sceneLightAt(light);
                                if (sceneLightKind(lInfo) == LIGHT_KIND_DIRECTIONAL && lInfo.radiance.w < 0.5) {
                                    w *= vsmSunVis;
                                }
                            }
                            diffuse = ev.diffuse * w;
                            specular = ev.specular * w;
                        } else {
                            occludedSample = true;
                            occludedCanonical = (r.flags & RTXDI_RESERVOIR_FROM_CANONICAL) != 0u;
                        }
                    }
                }
            }
            if (sunIdx >= 0 && uint(sunIdx) < lightCount) {
                SceneLight sunInfo = sceneLightAt(uint(sunIdx));
                float sunMaskVis = (sunInfo.radiance.w < 0.5) ? vsmSunVis : 1.0;
                uint sunSeed = rtxdiHash(i ^ 0x9e3779b9u);
                float fFrame = float(restirHistoryFrame().x & 1023u);
                float2 sunUv = frac(
                    float2(rtxdiRand(sunSeed), rtxdiRand(sunSeed))
                    + fFrame * float2(0.7548776662, 0.5698402910)
                );
                bool leaf = (s.sky < 0.0) || ((mat.flags & SURFACE_MAT_FLAG_FOLIAGE) != 0u);
                if (restirSeparateSunSigma() && !leaf) {
                    // Separate NRD SIGMA sun shadow channel on opaque surfaces: write scalar
                    // visibility + closest occluder hit distance (metres) while keeping `raw`
                    // 100% pure local lights. Thin two-sided foliage cards (`leaf`) stay in
                    // ReLAX's disjoint volumetric leaf class (which never mixes with opaque pixels)
                    // so subpixel leaf-card normal flips are spatiotemporally denoised cleanly.
                    RtxdiLightEval centerEv = rtxdiEvaluateSample(s, mat, uint(sunIdx), float2(0.0, 0.0), camEye, rayBias);
                    if (!centerEv.valid) {
                        sunSample = float2(0.0, -1.0);
                    } else if (sunMaskVis <= 0.001) {
                        // VSM-occluded (hard skinned/regional shadow): tight 0.05m contact distance.
                        sunSample = float2(0.0, 0.05);
                    } else {
                        float3 N = surfaceNormal(s);
                        float3 axis = sunInfo.directionRange.xyz;
                        float angularSin = sunInfo.directionRange.w;
                        float3 sunDir = angularSin > 0.0 ? rtxdiSphericalCap(sunUv, angularSin, axis) : axis;
                        if (dot(N, sunDir) <= 0.001) {
                            sunDir = normalize(sunDir + N * (0.002 - dot(N, sunDir)));
                        }
                        float3 sunOrigin = s.point.xyz + N * rayBias;
                        float hitDist = rayShadowHitDist(sunOrigin, sunDir, 1e20);
                        float vis = hitDist < 0.0 ? sunMaskVis : 0.0;
                        float outDist = hitDist >= 0.0 ? hitDist : (sunMaskVis < 0.999 ? 1.5 : -1.0);
                        sunSample = float2(vis, outDist);
                    }
                } else if (sunMaskVis > 0.001) {
                    RtxdiLightEval sunEv = rtxdiEvaluateSample(s, mat, uint(sunIdx), sunUv, camEye, rayBias);
                    if (sunEv.valid && (sunEv.rayDist < 0.003 || !rayOccluded(sunEv.rayOrigin, sunEv.rayDir, sunEv.rayDist))) {
                        diffuse += sunEv.diffuse * sunMaskVis;
                        specular += sunEv.specular * sunMaskVis;
                    }
                }
            }
            if (secIdx >= 0 && uint(secIdx) < lightCount && secIdx != sunIdx) {
                SceneLight secInfo = sceneLightAt(uint(secIdx));
                float secMaskVis = (secInfo.radiance.w < 0.5) ? vsmSunVis : 1.0;
                if (secMaskVis > 0.001) {
                    uint secSeed = rtxdiHash(i ^ 0x85ebca6bu);
                    float fFrame = float(restirHistoryFrame().x & 1023u);
                    float2 secUv = frac(
                        float2(rtxdiRand(secSeed), rtxdiRand(secSeed))
                        + fFrame * float2(0.7548776662, 0.5698402910)
                    );
                    RtxdiLightEval secEv = rtxdiEvaluateSample(s, mat, uint(secIdx), secUv, camEye, rayBias);
                    if (secEv.valid && (secEv.rayDist < 0.003 || !rayOccluded(secEv.rayOrigin, secEv.rayDir, secEv.rayDist))) {
                        diffuse += secEv.diffuse * secMaskVis;
                        specular += secEv.specular * secMaskVis;
                    }
                }
            }
        }
    }

    if (s.id != 0u) {
        bool leaf = (s.sky < 0.0) || ((surfaceMaterials[i].flags & SURFACE_MAT_FLAG_FOLIAGE) != 0u);
        float skyScale = leaf ? skyVisibility(s) : (skyVisibility(s) * RTXDI_INV_PI);
        diffuse += restirCfg.canopySky.rgb * skyScale;
    }

    Radiance outRad;
    outRad.color = float4(max(diffuse, float3(0.0)), luma(max(diffuse, float3(0.0))));
    float3 specPos = max(specular, float3(0.0));
    float occFlag = occludedCanonical ? -2.0 : -1.0;
    outRad.moments = float4(specPos, occludedSample ? occFlag : luma(specPos));
    raw[i] = outRad;
    if (restirSeparateSunSigma()) {
        rawSunShadow[i] = sunSample;
    }
}
#endif
