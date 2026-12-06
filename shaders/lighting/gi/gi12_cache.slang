#include "lighting/restir/restir_types.slang"
#include "lighting/gi/gi12_types.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<Cell> cells;
[[vk::binding(1, 0)]] RWStructuredBuffer<Samples> batches;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> clockBuf;
#ifndef CLEAR_BATCH
[[vk::binding(3, 0)]] StructuredBuffer<Path> paths;
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint i = dispatchThreadID.x;
    uint cellsLen, cellsStride;
    cells.GetDimensions(cellsLen, cellsStride);
    if (i >= cellsLen) return;
#ifdef CLEAR_BATCH
    Samples cleared;
    cleared.first = uint4(0u);
    cleared.second = uint4(0u);
    cleared.representative = uint4(INVALID);
    batches[i] = cleared;
    if (clockBuf[0].x - cells[i].tag.y > 32u) {
        Cell empty;
        empty.tag = uint4(0u);
        empty.firstDirect = float4(0.0);
        empty.secondDirect = float4(0.0);
        empty.indirect = float4(0.0);
        empty.firstLamp = emptyReservoir();
        empty.secondLamp = emptyReservoir();
        empty.pending = uint4(0u);
        cells[i] = empty;
    }
#else
    Samples s = batches[i];
    if (s.first.w > 0u) {
        cells[i].firstDirect = accumulate(cells[i].firstDirect, decodeLight(s.first.xyz), float(min(s.first.w, SAMPLE_CAP)), 12.0);
    }
    if (s.second.w > 0u) {
        cells[i].secondDirect = accumulate(cells[i].secondDirect, decodeLight(s.second.xyz), float(min(s.second.w, SAMPLE_CAP)), 12.0);
    }
    if (s.representative.x != INVALID) cells[i].firstLamp = paths[s.representative.x].firstLamp;
    if (s.representative.y != INVALID) cells[i].secondLamp = paths[s.representative.y].secondLamp;
    uint4 p = cells[i].pending;
    if (p.w > 0u) {
        cells[i].indirect = accumulate(cells[i].indirect, decodeLight(p.xyz), float(min(p.w, SAMPLE_CAP)), 16.0);
        cells[i].pending = uint4(0u);
    }
#endif
}
