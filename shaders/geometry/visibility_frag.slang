#ifdef PLANTS
#include "geometry/cluster_coverage.slang"
#endif

[shader("fragment")]
uint2 main(
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_IN
#ifdef PLANTS
    , [[vk::location(1)]] nointerpolation uint2 transition : TRANSITION_IN
    , float4 fragCoord : SV_Position
#endif
) : SV_Target0 {
#ifdef PLANTS
    if (transition.x != 0xffff0000u && !coversLod(uint2(fragCoord.xy), transition)) {
        discard;
    }
#endif
    return id;
}
