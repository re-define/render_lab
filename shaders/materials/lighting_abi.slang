#pragma once
#include "lighting/restir/restir_types.slang"

// Canonical Material Lighting ABI v2 (fixed bindings 8..14 after visibility-resolve 0..7):
//   8: Environment (Hardware TextureCube<float4> prefiltered specular + sky mip chain)
//   9: EnvironmentControls (IblControlsData, 256 B including L2 spherical harmonics)
//  10: Direct (Radiance[])
//  11: DirectControls (RestirConfigData, 224 B)
//  12: IndirectDiffuse (float4[])
//  13: SceneLights (packed scene light table)
//  14: ShadowMask (per-pixel directional visibility float[])
#define IBL_TABLES 8
#define IBL_CONFIG 9
#include "lighting/ibl/ibl.slang"
#include "lighting/ibl/ibl_brdf.slang"

[[vk::binding(10, 0)]] StructuredBuffer<Radiance> directLight;
#define RESTIR_CONFIG 11
#include "lighting/restir/restir_controls.slang"
[[vk::binding(12, 0)]] StructuredBuffer<float4> indirectLight;
#define SCENE_LIGHT_BINDING 13
#include "common/scene_lights.slang"
[[vk::binding(14, 0)]] StructuredBuffer<float> shadowMask;

static const uint LIGHTING_FLAG_SCENE_LIGHTS   = 1u << 0u;
static const uint LIGHTING_FLAG_SHADOW_MASK    = 1u << 1u;
static const uint LIGHTING_FLAG_DEFERRED_STACK = 1u << 2u;
static const uint LIGHTING_FLAG_HAS_DIRECT     = 1u << 3u;
static const uint LIGHTING_FLAG_HAS_INDIRECT   = 1u << 4u;
static const uint LIGHTING_FLAG_HAS_ENV        = 1u << 5u;
