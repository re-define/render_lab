#pragma once

// Canonical RayScene shader binding tables & 8-byte-aligned TLAS push-constant offsets.
// Keep in sync with `src/render/accel/attributes.rs::tlas_push_offset`,
// `src/render/lighting/restir/{graph,ray_scene}.rs`, and `src/render/lighting/diffuse_gi{,/trace}.rs`.

#define RAY_TLAS_PUSH_OFFSET(BINDING_COUNT) ((((BINDING_COUNT) + 1u) & ~1u) * 4u)

// -----------------------------------------------------------------------------
// Direct Lighting / Shadow Ray Contract (`mega_shadow_rgen`, `proxy_shadow`,
// `inline_shadow`, `mega_shadow_rahit`, `restir_light`)
// -----------------------------------------------------------------------------
#define RAY_SHADOW_SURFACES_BINDING           0
#define RAY_SHADOW_LIGHTS_BINDING             1
#define RAY_SHADOW_CONFIG_BINDING             2
#define RAY_SHADOW_HISTORY_BINDING            3
#define RAY_SHADOW_SELECTED_BINDING           4

// Hardware shadow ray bindings (Proxy/Inline: 7 initial / 9 final, Mega: 9 initial / 11 final).
#define RAY_SHADOW_HW_RAW_BINDING             5
#define RAY_SHADOW_HW_MATERIALS_BINDING       6
#define RAY_SHADOW_HW_CLUSTER_META_BINDING    7
#define RAY_SHADOW_HW_CLUSTER_VIEW_BINDING    8
#define RAY_SHADOW_HW_PROXY_SUN_MASK_BINDING  7
#define RAY_SHADOW_HW_PROXY_SUN_OUT_BINDING   8
#define RAY_SHADOW_HW_MEGA_SUN_MASK_BINDING   9
#define RAY_SHADOW_HW_MEGA_SUN_OUT_BINDING    10
#define RAY_SHADOW_PROXY_BINDING_COUNT        7
#define RAY_SHADOW_PROXY_FINAL_BINDING_COUNT  9
#define RAY_SHADOW_MEGA_BINDING_COUNT         9
#define RAY_SHADOW_MEGA_FINAL_BINDING_COUNT   11

// Software BVH shadow ray bindings (11 initial / 13 final).
#define RAY_SHADOW_SW_NODES_BINDING           5
#define RAY_SHADOW_SW_TRIANGLES_BINDING       6
#define RAY_SHADOW_SW_RAW_BINDING             7
#define RAY_SHADOW_SW_DEFORMED_NODES_BINDING  8
#define RAY_SHADOW_SW_DEFORMED_TRIS_BINDING   9
#define RAY_SHADOW_SW_MATERIALS_BINDING       10
#define RAY_SHADOW_SW_SUN_MASK_BINDING        11
#define RAY_SHADOW_SW_SUN_OUT_BINDING         12

// -----------------------------------------------------------------------------
// GI-1.2 Ray Contract (`gi12_trace`, `gi12_inline`, `gi12_proxy`, `gi12_mega`,
// `gi12_hit_rchit`, `gi12_cluster_rchit`, `mega_gi.rahit`)
// -----------------------------------------------------------------------------
#define RAY_GI_SURFACES_BINDING               0
#define RAY_GI_LIGHTS_BINDING                 1
#define RAY_GI_CONFIG_BINDING                 2
#define RAY_GI_CLOCK_BINDING                  3
#define RAY_GI_MATERIALS_BINDING              4
#define RAY_GI_ATLAS_BINDING                  7

// Hardware GI-1.2 closest-hit streams & outputs (Proxy/Inline: 12, Mega: 17).
#define RAY_GI_HW_GEOMETRY_STREAMS_BINDING    5
#define RAY_GI_HW_INSTANCE_ATTRS_BINDING      6
#define RAY_GI_HW_CACHE_BINDING               8
#define RAY_GI_HW_BATCH_BINDING               9
#define RAY_GI_HW_PATH_BINDING                10
#define RAY_GI_HW_PROXY_SURFACE_HITS_BINDING  11
#define RAY_GI_HW_CLUSTER_META_BINDING        11
#define RAY_GI_HW_CLUSTER_VIEW_BINDING        12
#define RAY_GI_HW_MEGA_SURFACE_HITS_BINDING   16
#define RAY_GI_PROXY_BINDING_COUNT            12
#define RAY_GI_MEGA_BINDING_COUNT             17

// Software BVH GI-1.2 bindings (14 bindings).
#define RAY_GI_SW_NODES_BINDING               5
#define RAY_GI_SW_TRIANGLES_BINDING           6
#define RAY_GI_SW_CACHE_BINDING               10
#define RAY_GI_SW_BATCH_BINDING               11
#define RAY_GI_SW_PATH_BINDING                12
#define RAY_GI_SW_SURFACE_HITS_BINDING        13

// Ray preview debug pipeline (3 bindings: triangles, viewBuf, pixels).
#define RAY_PREVIEW_BINDING_COUNT             3
