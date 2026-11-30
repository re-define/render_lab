#include "forest_stream.glsl"
layout(binding=0,std430) readonly buffer View {Frame f;};
layout(binding=1,std430) readonly buffer Models {mat4 model[];};
layout(binding=3,std430) readonly buffer GeometryStart {uint firstWords[];};
layout(binding=4,std430) readonly buffer GeometryContinuation {uint nextWords[];};

// The CPU binds a continuation only for packets spanning two 64 KiB pages.
bool geometryRange(uint base,uint count) {
    uint a=uint(firstWords.length()),b=uint(nextWords.length());
    if(base>=a) {
        uint start=base-a;
        return start<b && count<=b-start;
    }
    return count<=a-base || count-(a-base)<=b;
}
uint getWord(uint i) {
    uint n=uint(firstWords.length());
    if(i<n)return firstWords[i];
    i-=n;
    return i<uint(nextWords.length())?nextWords[i]:0u;
}
