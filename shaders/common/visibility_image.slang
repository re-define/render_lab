#pragma once

[[vk::binding(0, 0)]] Texture2D<uint2> visibilityImage;

inline uint2 visibilityAt(uint2 pixel) {
    return visibilityImage.Load(int3(int2(pixel), 0)).xy;
}

inline uint2 visibilityAtIndex(uint index, uint2 screen) {
    return visibilityAt(uint2(index % screen.x, index / screen.x));
}
