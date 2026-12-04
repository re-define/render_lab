// World-space shading normal, ray parameter, interpolated UV and GI material slot.
struct SceneRayHit { vec3 normal; float distance; vec2 uv; uint material; vec2 secondaryUv; uint tint; };
