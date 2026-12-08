#include "common/paged_table.slang"
#include "geometry/cluster.slang"
#include "common/scene_slots.slang"
#include "common/regional_handoff.slang"

struct AssetRow {
    uint4 refs;
    uint4 flags;
    uint4 skin;
};

struct Item {
    Instance obj;
    uint4 refs;
    uint4 appearance;
};

struct Previous {
    float4x4 transform;
    uint4 info;
};

#ifdef REGIONAL_SLOTS
struct RegionSpan {
    uint4 range;
    uint4 materialAndBones;
    uint4 history;
};
[[vk::binding(0, 0)]] StructuredBuffer<RegionSpan> spans;
PAGED_TABLE(1, SceneModel, ModelPage, ModelRoot, modelAt, 9)
#else
[[vk::binding(0, 0)]] StructuredBuffer<uint4> slots;
[[vk::binding(1, 0)]] StructuredBuffer<SceneModel> current;
#endif
[[vk::binding(2, 0)]] StructuredBuffer<SceneModel> previous;
PAGED_TABLE(3, SceneMaterial, MaterialPage, MaterialRoot, materialAt, 9)
[[vk::binding(4, 0)]] StructuredBuffer<AssetRow> assets;
[[vk::binding(5, 0)]] RWStructuredBuffer<Instance> instances;
[[vk::binding(6, 0)]] RWStructuredBuffer<Item> items;
[[vk::binding(7, 0)]] RWStructuredBuffer<Previous> motions;

struct Params {
    [[vk::offset(32)]] uint count;
    uint temporal;
    uint valid;
    uint prevWindValid;
    float originWindPhase;
    float eyeX;
    float eyeZ;
    float radius;
    float band;
    uint originSeed;
};
[[vk::push_constant]] Params p;

inline bool mat4Equal(float4x4 a, float4x4 b) {
    return all(a[0] == b[0]) && all(a[1] == b[1]) && all(a[2] == b[2]) && all(a[3] == b[3]);
}

inline float4x4 inverse4x4(float4x4 m) {
    float a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], a03 = m[0][3];
    float a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], a13 = m[1][3];
    float a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], a23 = m[2][3];
    float a30 = m[3][0], a31 = m[3][1], a32 = m[3][2], a33 = m[3][3];

    float b00 = a00 * a11 - a01 * a10;
    float b01 = a00 * a12 - a02 * a10;
    float b02 = a00 * a13 - a03 * a10;
    float b03 = a01 * a12 - a02 * a11;
    float b04 = a01 * a13 - a03 * a11;
    float b05 = a02 * a13 - a03 * a12;
    float b06 = a20 * a31 - a21 * a30;
    float b07 = a20 * a32 - a22 * a30;
    float b08 = a20 * a33 - a23 * a30;
    float b09 = a21 * a32 - a22 * a31;
    float b10 = a21 * a33 - a23 * a31;
    float b11 = a22 * a33 - a23 * a32;

    float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    float invDet = 1.0 / det;

    return float4x4(
        ( a11 * b11 - a12 * b10 + a13 * b09) * invDet,
        (-a01 * b11 + a02 * b10 - a03 * b09) * invDet,
        ( a31 * b05 - a32 * b04 + a33 * b03) * invDet,
        (-a21 * b05 + a22 * b04 - a23 * b03) * invDet,

        (-a10 * b11 + a12 * b08 - a13 * b07) * invDet,
        ( a00 * b11 - a02 * b08 + a03 * b07) * invDet,
        (-a30 * b05 + a32 * b02 - a33 * b01) * invDet,
        ( a20 * b05 - a22 * b02 + a23 * b01) * invDet,

        ( a10 * b10 - a11 * b08 + a13 * b06) * invDet,
        (-a00 * b10 + a01 * b08 - a03 * b06) * invDet,
        ( a30 * b04 - a31 * b02 + a33 * b00) * invDet,
        (-a20 * b04 + a21 * b02 - a23 * b00) * invDet,

        (-a10 * b09 + a11 * b07 - a12 * b06) * invDet,
        ( a00 * b09 - a01 * b07 + a02 * b06) * invDet,
        (-a30 * b03 + a31 * b01 - a32 * b00) * invDet,
        ( a20 * b03 - a21 * b01 + a22 * b00) * invDet
    );
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID
) {
#ifdef REGIONAL_SLOTS
    uint block = groupID.x + groupID.y * 32768u;
    if (block >= p.count) return;
    RegionSpan span = spans[block];
    uint lane = groupThreadID.x;
    if (lane >= span.range.z) return;
    uint i = span.range.y + lane;
    uint4 slot = uint4(
        span.range.x + lane,
        span.range.w,
        span.materialAndBones.x,
        span.materialAndBones.y + lane * span.materialAndBones.z
    );
    SceneModel now = modelAt(slot.x);
    float2 shiftXZ = asfloat(span.history.zw);
    now.model[0][3] += shiftXZ.x;
    now.model[2][3] += shiftXZ.y;
    SceneModel old = now;
    uint token = span.materialAndBones.w + 4u * now.data.y;
    uint priorToken = 0u;
    if (span.history.y != 0xffffffffu) {
        old = previous[span.history.y + lane];
        priorToken = old.data.w;
    } else if (span.history.x != 0u) {
        priorToken = span.history.x + 4u * now.data.y;
    }
#else
    uint i = dispatchThreadID.x + groupID.y * 32768u * 64u;
    if (i >= p.count) return;
    uint4 slot = slots[2u * i];
    SceneModel now = current[slot.x];
    SceneModel old = now;
    uint token = slots[2u * i + 1u].x;
    uint priorToken = 0u;
    if (p.valid == 1u) {
        old = previous[slot.x];
        priorToken = token;
    } else if (p.valid == 2u) {
        SceneModel remapped = previous[i];
        priorToken = remapped.data.w;
        if (priorToken != 0u) old = remapped;
    }
#endif
    AssetRow asset = assets[slot.y];
    SceneMaterial m = materialAt(slot.z);

    Instance obj;
    obj.model = now.model;
    obj.color = m.color;
    obj.params = m.params;
    obj.mr = m.mr;
    obj.params.z = asfloat(now.data.x);
    obj.tex = m.tex;
    obj.routing = uint4(m.routing.x, i, slot.y, slot.w);
    obj.tex.w |= asset.flags.x;
#ifndef REGIONAL_SLOTS
    obj.tex.w |= now.data.w;
    if (p.temporal != 0u && p.valid != 0u && (priorToken == 0u || any(now.data.yz != old.data.yz))) {
        obj.tex.w |= TEMPORAL_REACTIVE;
    }
#endif
    if ((obj.tex.w & SKELETAL_POSE) != 0u) {
        if ((obj.tex.w & PLANT) != 0u) {
            // World-absolute cyclic phase slot: trunk & canopy at the same origin.xz share 1 slice.
            float phase = dot(matCol(now.model, 3).xz, float2(0.27, 0.34)) + p.originWindPhase;
            uint phaseSlot = uint(floor(frac(phase * (1.0 / TWO_PI)) * float(WIND_BANK_PHASES))) & (WIND_BANK_PHASES - 1u);
            obj.routing.w = asset.skin.y + phaseSlot * asset.skin.x;
        } else {
            // Tier 2 articulated actor: slot 0 is the 48-byte actor header, bones start at +1.
            obj.routing.w = slot.w * asset.skin.x + 1u;
        }
    }
    // Shading rows retain their material route. In culling rows the same word carries
    // the regional coverage and stable pattern used by both triangle and voxel visibility.
    uint coverage = 0u;
#ifdef REGIONAL_SLOTS
    float2 corner = asfloat(now.data.zw) + asfloat(span.history.zw);
    if (!any(isnan(corner))) {
        // Keep the DAG pattern stable even when the regional distance fade is disabled.
        float weight = p.band > 0.0 ? nearCellWeight(corner, float2(p.eyeX, p.eyeZ), p.radius, p.band) : 1.0;
        uint seed = cellPattern(int2(round(corner / 32.0)), p.originSeed);
        coverage = 0x80000000u | (seed << 16u) | uint(round(weight * 65535.0));
    }
#endif
    Instance cullObj = obj;
    cullObj.routing.x = coverage;
    instances[i] = cullObj;

    obj.routing.y = 0u;
    if ((obj.tex.w & SKELETAL_POSE) != 0u) obj.routing.z = asset.flags.y;
    applyAppearance(obj.color, obj.tex.w, now.appearance);
    Item item;
    item.obj = obj;
    item.refs = asset.refs;
    item.appearance = now.appearance;
    items[i] = item;
    if (p.temporal == 0u) return;

    Previous motion;
    motion.transform = float4x4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    );
    motion.info = uint4(token, priorToken, 4u, 0u);
    if (priorToken != 0u) {
        if ((obj.tex.w & SKELETAL_POSE) != 0u) {
            bool hasPrevPose = ((obj.tex.w & PLANT) == 0u) || (p.prevWindValid != 0u);
            if (hasPrevPose && asset.flags.z != 0xffffffffu) {
                motion.transform = old.model;
                motion.info.zw = uint2(5u, asset.flags.z);
            }
        } else if (mat4Equal(now.model, old.model)) {
            motion.info.z = 0u;
        } else if (abs(determinant(now.model)) > 0.0) {
            motion.transform = mul(old.model, inverse4x4(now.model));
            motion.info.z = 1u;
        }
    }
    motions[i] = motion;
}
