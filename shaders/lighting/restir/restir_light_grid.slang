#define RESTIR_CONFIG 0
#include "lighting/restir/restir_controls.slang"
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "lighting/restir/restir_light_grid_common.slang"

[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gridCounts;

#ifdef GRID_CLEAR

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint cell = dispatchThreadID.x;
    if (cell >= lightGridCellCount()) return;
    gridCounts[cell] = 0u;
}

#else

[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gridLists;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint lightIdx = dispatchThreadID.x;
    uint lightCount = restirCfg.options.y;
    if (lightIdx >= lightCount || !restirHasLocalGrid()) return;

    float cellSize = restirCfg.gridOriginCell.w;
    SceneLight l = sceneLightAt(lightIdx);
    if (!lightGridEligible(l, lightIdx, cellSize)) return;

    float3 aabbMin, aabbMax, sphereCenter;
    float sphereRadius;
    lightGridBounds(l, aabbMin, aabbMax, sphereCenter, sphereRadius);
    float r2 = sphereRadius * sphereRadius;

    float3 origin = restirCfg.gridOriginCell.xyz;
    int3 dims = int3(restirCfg.gridDims.xyz);
    int3 minCell = int3(floor((aabbMin - origin) / cellSize));
    int3 maxCell = int3(floor((aabbMax - origin) / cellSize));
    if (any(maxCell < int3(0, 0, 0)) || any(minCell >= dims)) return;

    minCell = clamp(minCell, int3(0, 0, 0), dims - 1);
    maxCell = clamp(maxCell, int3(0, 0, 0), dims - 1);

    for (int z = minCell.z; z <= maxCell.z; ++z) {
        for (int y = minCell.y; y <= maxCell.y; ++y) {
            for (int x = minCell.x; x <= maxCell.x; ++x) {
                float3 cellMin = origin + float3(float(x), float(y), float(z)) * cellSize;
                float3 cellMax = cellMin + cellSize;
                float3 closest = clamp(sphereCenter, cellMin, cellMax);
                float3 delta = closest - sphereCenter;
                if (dot(delta, delta) > r2) continue;

                uint cellIdx = (uint(z) * restirCfg.gridDims.y + uint(y)) * restirCfg.gridDims.x + uint(x);
                uint slot;
                InterlockedAdd(gridCounts[cellIdx], 1u, slot);
                if (slot < LIGHT_GRID_MAX_PER_CELL) {
                    gridLists[cellIdx * LIGHT_GRID_MAX_PER_CELL + slot] = lightIdx;
                }
            }
        }
    }
}

#endif
