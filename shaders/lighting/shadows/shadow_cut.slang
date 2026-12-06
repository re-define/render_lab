#pragma once

// Offsets/counts index the shared shadow-root ID table. Costs are physical
// CLAS pages, vertices and triangles. Identical ID ranges share one root.
struct RootCut {
    uint4 nativeIds;
    uint4 nativeCost;
    uint4 sourceIds;
    uint4 sourceCost;
};

static const uint CUT_OMITTED = 0u;
static const uint CUT_NATIVE = 1u;
static const uint CUT_TARGET = 2u;
static const uint CUT_SOURCE = 3u;
