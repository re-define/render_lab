#include "common/math.slang"
#include "lighting/accel/ray_bindings.slang"
#include "lighting/accel/ray_preview.slang"

struct PreviewView {
    float4x4 inverseVP;
    float4 eye;
    uint4 modes;
};

[[vk::binding(1, 0)]] StructuredBuffer<PreviewView> viewBuf;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> pixels;

// Three descriptor indices, followed by a pad word and the TLAS device address.
struct PreviewParams {
    [[vk::offset(RAY_TLAS_PUSH_OFFSET(RAY_PREVIEW_BINDING_COUNT))]] uint2 tlas;
};
[[vk::push_constant]] PreviewParams p;

inline RaytracingAccelerationStructure loadPreviewTlas(uint64_t addr) {
    return spirv_asm {
        OpExtension "SPV_KHR_ray_tracing";
        OpCapability RayTracingKHR;
        OpCapability PhysicalStorageBufferAddresses;
        result = OpConvertUToAccelerationStructureKHR $$RaytracingAccelerationStructure $addr
    };
}

inline RayHit traceHit(float3 origin, float3 direction) {
    RayHit surface = (RayHit)0;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.002;
    ray.Direction = direction;
    ray.TMax = 90.0;
    TraceRay(
        loadPreviewTlas(packU64(p.tlas)),
        RAY_FLAG_FORCE_OPAQUE,
        255u, 0u, 0u, 0u, ray, surface
    );
    return surface;
}

inline bool inShadow(float3 origin, float3 direction, float limit) {
    RayHit surface = (RayHit)0;
    surface.distance = 0.0;
    RayDesc ray;
    ray.Origin = origin;
    ray.TMin = 0.002;
    ray.Direction = direction;
    ray.TMax = limit;
    TraceRay(
        loadPreviewTlas(packU64(p.tlas)),
        RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER,
        255u, 0u, 0u, 0u, ray, surface
    );
    return surface.distance >= 0.0;
}

inline float3 sky(float3 dir) {
    return lerp(float3(0.20, 0.25, 0.35), float3(0.69, 0.79, 0.92), clamp(dir.y * 0.9 + 0.20, 0.0, 1.0));
}

inline float3 direct(RayHit h, float3 position) {
    float3 delta = float3(-3.6, 6.4, 3.5) - position;
    float dist = length(delta);
    float3 light = delta / dist;
    float cosine = max(dot(h.normal, light), 0.0);
    float visible = cosine > 0.0 && !inShadow(position + h.normal * 0.006, light, dist - 0.01) ? 1.0 : 0.0;
    return h.material.rgb * (0.09 + visible * cosine * 48.0 / dot(delta, delta));
}

[shader("raygeneration")]
void main() {
    PreviewView v = viewBuf[0];
    uint2 launchId = DispatchRaysIndex().xy;
    uint2 launchSize = DispatchRaysDimensions().xy;
    float2 uv = (float2(launchId) + 0.5) / float2(launchSize) * 2.0 - 1.0;
    float4 farPoint = mul(v.inverseVP, float4(uv, 0.01, 1.0));
    float3 direction = normalize(farPoint.xyz / farPoint.w - v.eye.xyz);
    RayHit primary = traceHit(v.eye.xyz, direction);
    float3 color = v.modes.x == 0u ? sky(direction) : float3(0.02);
    if (primary.distance >= 0.0) {
        float3 position = v.eye.xyz + direction * primary.distance;
        if (v.modes.x == 1u) {
            color = primary.normal * 0.5 + 0.5;
        } else if (v.modes.x == 4u) {
            float3 delta = float3(-3.6, 6.4, 3.5) - position;
            bool occluded = inShadow(position + primary.normal * 0.006, normalize(delta), length(delta) - 0.01);
            color = float3(occluded ? 0.13 : 0.85);
        } else if (v.modes.x == 2u) {
            color = float3(exp(-primary.distance * 0.12));
        } else {
            float3 reflected = float3(0.0);
            if (primary.material.w > 0.0) {
                float3 ray = reflect(direction, primary.normal);
                float3 origin = position + primary.normal * 0.008;
                RayHit secondary = traceHit(origin, ray);
                reflected = secondary.distance < 0.0 ? sky(ray) : direct(secondary, origin + ray * secondary.distance);
                reflected *= lerp(float3(1.0), primary.material.rgb, 0.5);
            }
            color = v.modes.x == 3u ? reflected : lerp(direct(primary, position), reflected, primary.material.w);
        }
    }
    if (v.modes.x != 1u && v.modes.x != 2u && v.modes.x != 4u) {
        color = pow(max(color, float3(0.0)), float3(1.0 / 2.2));
    }
    pixels[launchId.y * launchSize.x + launchId.x] = packUnorm4x8(float4(color.bgr, 1.0));
}
