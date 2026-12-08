#include "common/visibility_image.slang"
#include "geometry/cluster.slang"

[[vk::binding(1, 0)]] Texture2D<float> sceneDepth;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> pixels;

struct Item {
    Instance obj;
    uint4 refs;
    uint4 appearance;
};

[[vk::binding(3, 0)]] StructuredBuffer<Item> items;
#ifdef OCCLUDING_DEPTH
#define PARAM_OFFSET 24
[[vk::binding(4, 0)]] Texture2D<float> occludingDepth;
#else
#define PARAM_OFFSET 16
#endif

struct Params {
    [[vk::offset(PARAM_OFFSET)]] uint2 size;
    float width;
    float relativeDepthStep;
    uint2 selection;
    uint selectMode;
    float jitterX;
    float jitterY;
};
[[vk::push_constant]] Params p;

static const int2 offsets[8] = {
    int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
    int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
};

inline int2 renderPixel(int2 xy) {
    uint depthW, depthH;
    sceneDepth.GetDimensions(depthW, depthH);
    float2 rp = (float2(xy) + 0.5) * float2(depthW, depthH) / float2(p.size) + float2(p.jitterX, p.jitterY);
    return clamp(int2(floor(rp)), int2(0, 0), int2(int(depthW) - 1, int(depthH) - 1));
}

inline bool enabled(uint object) {
    if (object == 0u) return false;
    if (p.selectMode == 1u) {
        uint2 id = items[object - 1u].appearance.yz;
        if (all(id == p.selection)) return true;
        if ((id.y & 0xe0000000u) != 0xc0000000u) return false;
        uint2 owner = uint2((id.x >> 8u) | (id.y << 24u), ((id.y & 0x1fffffffu) >> 8u) + 65536u);
        return all(owner == p.selection);
    }
    uint policy = items[object - 1u].appearance.w;
    uint style = (policy >> 2u) & 7u;
    bool image = style == 4u && (policy & 3u) != 2u;
    if (p.selectMode == 2u) return image;
    if (p.selectMode == 3u) return image || (style == 0u && (items[object - 1u].obj.tex.w & 65537u) == 65536u);
    return style == 0u && (items[object - 1u].obj.tex.w & 65537u) != 0u;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    int2 xy = int2(dispatchThreadID.xy);
    if (any(xy >= int2(p.size))) return;
    uint i = uint(xy.y) * p.size.x + uint(xy.x);
    int2 rpXY = renderPixel(xy);
    uint current = visibilityAt(uint2(rpXY)).x;
    float depth = sceneDepth.Load(int3(rpXY, 0)).x;
    float edge = 0.0;
    int maxR = int(ceil(p.width));
    for (int j = 0; j < 8; ++j) {
        for (int r = 1; r <= maxR; ++r) {
            int2 q = clamp(xy + offsets[j] * r, int2(0, 0), int2(p.size) - 1);
            int2 rpQ = renderPixel(q);
            uint neighbor = visibilityAt(uint2(rpQ)).x;
            // Ink the farther side of an occlusion step. Normalize by inverse
            // depth so moving the camera does not require a new threshold.
            bool silhouette = current == 0u && neighbor != 0u;
            float nearDepth = sceneDepth.Load(int3(rpQ, 0)).x;
#ifdef OCCLUDING_DEPTH
            // The source edge and the target pixel must both lie in front of the landscape.
            if (nearDepth <= max(occludingDepth.Load(int3(rpQ, 0)).x,
                                 occludingDepth.Load(int3(rpXY, 0)).x)) continue;
#endif
            bool depthEdge = current != 0u && neighbor != 0u &&
                nearDepth - depth > p.relativeDepthStep * max(1e-6, nearDepth);
            if ((silhouette || depthEdge || (p.selectMode == 1u && current != neighbor && nearDepth >= depth)) &&
                enabled(neighbor) && (p.selectMode != 1u || !enabled(current))) {
                edge = max(edge, clamp(p.width + 1.0 - length(float2(offsets[j] * r)), 0.0, 1.0));
            }
        }
    }
    if (edge > 0.0) {
        pixels[i] = packUnorm4x8(lerp(unpackUnorm4x8(pixels[i]), unpackUnorm4x8(p.selectMode == 1u ? 0xffffbf31u : 0xff33283bu), edge));
    }
}
