#include "common/paged_table.slang"
#include "common/scene_slots.slang"

struct Draw {
    uint4 slots;
    uint4 geometry;
    uint4 appearance;
};

struct Item {
    float4x4 model;
    SceneMaterial material;
    uint4 geometry;
    uint4 appearance;
};

[[vk::binding(0, 0)]] StructuredBuffer<Draw> draws;
[[vk::binding(1, 0)]] StructuredBuffer<SceneModel> models;
PAGED_TABLE(2, SceneMaterial, MaterialPage, MaterialRoot, materialAt, 9)
[[vk::binding(3, 0)]] StructuredBuffer<SceneMaterial> overrides;
[[vk::binding(4, 0)]] RWStructuredBuffer<Item> items;
#ifdef PLACED
[[vk::binding(5, 0)]] StructuredBuffer<float4x4> placed;
#define PUSH_OFFSET 24
#else
#define PUSH_OFFSET 20
#endif

struct Params {
    [[vk::offset(PUSH_OFFSET)]] uint base;
    uint count;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID) {
    uint i = dispatchThreadID.x + groupID.y * 32768u * 64u;
    if (i >= p.count) return;
    Draw draw = draws[i];
    float4x4 model = float4x4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    );
    if (draw.slots.x != 0xffffffffu) {
#ifdef PLACED
        if ((draw.slots.x & 0x80000000u) != 0u) model = placed[draw.slots.x & 0x7fffffffu];
        else
#endif
        model = models[draw.slots.x].model;
    }
    SceneMaterial material = materialAt(draw.slots.y);
    if (draw.slots.w != 0xffffffffu) material = overrides[draw.slots.w];
    material.tex.w |= draw.slots.z;
    applyAppearance(material.color, material.tex.w, draw.appearance);
    Item item;
    item.model = model;
    item.material = material;
    item.geometry = draw.geometry;
    item.appearance = draw.appearance;
    items[p.base + i] = item;
}
