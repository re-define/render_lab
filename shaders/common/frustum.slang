#pragma once
#include "common/math.slang"

inline bool outsidePlane(float4 plane, float4 sphere) {
    return dot(plane, float4(sphere.xyz, 1.0)) < -(sphere.w + 1e-5) * length(plane.xyz);
}

// Under -matrix-layout-column-major, Slang m[r] is row r of matrix m
// (identical to GLSL transpose(m)[r]).
inline bool outsideFrustum(float4x4 m, float4 sphere) {
    return outsidePlane(m[3] + m[0], sphere) || outsidePlane(m[3] - m[0], sphere) ||
           outsidePlane(m[3] + m[1], sphere) || outsidePlane(m[3] - m[1], sphere) ||
           outsidePlane(m[2], sphere)        || outsidePlane(m[3] - m[2], sphere);
}
