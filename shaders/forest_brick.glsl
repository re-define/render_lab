#include "forest_geometry.glsl"
vec4 brickTransform(uint i) {
    return uintBitsToFloat(uvec4(getWord(i),getWord(i+1),getWord(i+2),getWord(i+3)));
}
