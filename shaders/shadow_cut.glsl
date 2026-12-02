// Offsets/counts index the shared shadow-root ID table. Costs are physical
// CLAS pages, vertices and triangles. Identical ID ranges share one root.
struct RootCut {
    uvec4 nativeIds;
    uvec4 nativeCost;
    uvec4 sourceIds;
    uvec4 sourceCost;
};
const uint CUT_OMITTED=0u, CUT_NATIVE=1u, CUT_TARGET=2u, CUT_SOURCE=3u;
