#include "common/math.slang"
#include "common/visibility_image.slang"
#include "common/motion.slang"

[[vk::binding(1, 0)]] Texture2D<float> surfaceDepth;

#define SCENE_COLOR_BINDING 2
#include "common/effect_color.slang"

// View SSBO std430 layout (16-byte float4 slots):
//   slots 0..3: mat4 vp
//   slots 4..7: mat4 invVP
//   slot  8:    float4 eye
//   slot  9:    uint4 config (.x = river count, .y = hasMotion)
//   slots 10 + i*5 .. +4: Reflector rivers[i] = { mat4 inverseModel (4 slots), uint4 info (1 slot) }
[[vk::binding(3, 0)]] StructuredBuffer<float4> viewRaw;

struct Streams {
    uint2 vertices;
    uint2 faces;
};
[[vk::binding(4, 0)]] StructuredBuffer<Streams> streams;
[[vk::binding(5, 0)]] RWStructuredBuffer<MotionSample> motionSamples;

inline float4x4 viewMat4(uint baseSlot) {
    return mat4FromCols(
        viewRaw[baseSlot],
        viewRaw[baseSlot + 1u],
        viewRaw[baseSlot + 2u],
        viewRaw[baseSlot + 3u]
    );
}

inline uint4 riverInfo(uint i) {
    return asuint(viewRaw[10u + i * 5u + 4u]);
}

inline float4x4 riverInverseModel(uint i) {
    return viewMat4(10u + i * 5u);
}

inline int water(uint id) {
    uint count = asuint(viewRaw[9]).x;
    for (uint i = 0u; i < count; ++i) {
        if (id == riverInfo(i).x) return int(i);
    }
    return -1;
}

inline float3 worldPos(int2 q, int2 size, float4x4 invVP) {
    float2 ndc = 2.0 * (float2(q) + 0.5) / float2(size) - 1.0;
    float4 h = mul(invVP, float4(ndc, surfaceDepth.Load(int3(q, 0)), 1.0));
    return h.xyz / h.w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint w, h;
    surfaceDepth.GetDimensions(w, h);
    int2 size = int2(w, h);
    int2 q = int2(dispatchThreadID.xy);
    if (any(q >= size)) return;

    uint2 surface = visibilityAt(uint2(q));
    int owner = water(surface.x);
    if (owner < 0) return;

    float4x4 vp = viewMat4(0u);
    float4x4 invVP = viewMat4(4u);
    float3 eye = viewRaw[8].xyz;

    float3 pos = worldPos(q, size, invVP);
    float4x4 invModel = riverInverseModel(uint(owner));
    float2 local = mul(invModel, float4(pos, 1.0)).xz;

    Streams geometry = streams[uint(owner)];
    float4* verts = (float4*)packU64(geometry.vertices);
    uint4* faces = (uint4*)packU64(geometry.faces);
    uint3 tri = faces[surface.y].xyz;

    float2 a = verts[2u * tri.x].xz;
    float2 b = verts[2u * tri.y].xz - a;
    float2 c = verts[2u * tri.z].xz - a;
    float2 delta = local - a;
    float det = b.x * c.y - b.y * c.x;
    float2 weights = clamp(float2(delta.x * c.y - delta.y * c.x, b.x * delta.y - b.y * delta.x) / det, float2(0.0), float2(1.0));
    float3 localNormal = verts[2u * tri.x + 1u].xyz * (1.0 - weights.x - weights.y)
        + verts[2u * tri.y + 1u].xyz * weights.x
        + verts[2u * tri.z + 1u].xyz * weights.y;
    float3 n = normalize(mul(transpose(mat3FromMat4(invModel)), localNormal));

    float3 incident = normalize(pos - eye);
    float3 ray = reflect(incident, n);
    float grazing = pow(1.0 - clamp(-dot(incident, n), 0.0, 1.0), 2.0);
    float distance = 0.30;
    for (int i = 0; i < 42; ++i) {
        float3 at = pos + n * 0.09 + ray * distance;
        float4 clip = mul(vp, float4(at, 1.0));
        if (clip.w <= 0.0) return;
        float2 uv = 0.5 + 0.5 * clip.xy / clip.w;
        if (any(uv < float2(0.001)) || any(uv > float2(0.999))) return;
        int2 hit = int2(uv * float2(size));
        uint target = visibilityAt(uint2(hit)).x;
        if (target != 0u && water(target) < 0) {
            float gap = length(at - eye) - length(worldPos(hit, size, invVP) - eye);
            if (gap >= 0.0 && gap < 0.55 + 0.14 * distance) {
                float edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
                float confidence = 1.0 - smoothstep(0.08, 0.55 + 0.14 * distance, gap);
                float alpha = (0.13 + 0.43 * grazing) * confidence * smoothstep(0.0, 0.07, edge) * (1.0 - smoothstep(50.0, 100.0, distance));
                uint pixel = uint(q.y * size.x + q.x);
                float3 original = loadSceneColor(pixel);
                float3 reflected = loadSceneColor(uint(hit.y * size.x + hit.x));
                storeSceneColor(pixel, lerp(original, reflected * float3(0.91, 0.94, 0.91), alpha));
                // Reflected banks move opposite to surface advection; mark SSR pixels reactive and
                // drop MOTION_TRACKED so TAA/DLSS will not smear reflected foliage downstream.
                if (asuint(viewRaw[9]).y != 0u && alpha > 0.02) {
                    uint mFlags = motionSamples[pixel].flags & ~MOTION_TRACKED;
                    motionSamples[pixel].flags = packMotionReactive(mFlags, max(0.75, alpha));
                }
                return;
            }
        }
        distance = distance * 1.085 + 0.27;
    }
}
