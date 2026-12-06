#pragma once

// Shared Slang math, matrix, bit-packing, and Vulkan/SPIR-V helpers for render_lab.
// Compiled with `-matrix-layout-column-major`, so:
//   - Memory layout of float4x4/float3x3 matches glam::Mat4/Mat3 (column-major).
//   - mul(M, v) matches GLSL (M * v); mul(A, B) matches GLSL (A * B).
//   - M[r] in Slang is ROW r, whereas GLSL M[c] is COLUMN c. Use matCol / mat*FromCols below.

static const float PI = 3.14159265358979323846;
static const float TWO_PI = 6.28318530717958647692;
static const float INV_PI = 0.31830988618379067154;

inline float4 matCol(float4x4 m, int c) {
    return float4(m[0][c], m[1][c], m[2][c], m[3][c]);
}

inline float3 matCol(float3x3 m, int c) {
    return float3(m[0][c], m[1][c], m[2][c]);
}

inline float3x3 mat3FromCols(float3 c0, float3 c1, float3 c2) {
    return float3x3(
        c0.x, c1.x, c2.x,
        c0.y, c1.y, c2.y,
        c0.z, c1.z, c2.z
    );
}

inline float4x4 mat4FromCols(float4 c0, float4 c1, float4 c2, float4 c3) {
    return float4x4(
        c0.x, c1.x, c2.x, c3.x,
        c0.y, c1.y, c2.y, c3.y,
        c0.z, c1.z, c2.z, c3.z,
        c0.w, c1.w, c2.w, c3.w
    );
}

inline float2x2 mat2FromCols(float2 c0, float2 c1) {
    return float2x2(
        c0.x, c1.x,
        c0.y, c1.y
    );
}

inline float3x3 mat3FromMat4(float4x4 m) {
    return float3x3(
        m[0].xyz,
        m[1].xyz,
        m[2].xyz
    );
}

inline float3 safeNormalize(float3 v) {
    float lenSq = dot(v, v);
    return lenSq > 1e-12 ? v * rsqrt(lenSq) : float3(0.0, 1.0, 0.0);
}

inline uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float hashToUnitFloat(inout uint rng) {
    rng = pcgHash(rng);
    return float(rng & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

inline uint64_t packU64(uint2 v) {
    return (uint64_t(v.y) << 32) | uint64_t(v.x);
}

inline uint packUnorm4x8(float4 v) {
    uint4 u = uint4(round(clamp(v, 0.0, 1.0) * 255.0));
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
}

inline float4 unpackUnorm4x8(uint p) {
    return float4(
        float(p & 0xFFu),
        float((p >> 8u) & 0xFFu),
        float((p >> 16u) & 0xFFu),
        float((p >> 24u) & 0xFFu)
    ) * (1.0 / 255.0);
}

inline uint packHalf2x16(float2 v) {
    return (f32tof16(v.x) & 0xFFFFu) | ((f32tof16(v.y) & 0xFFFFu) << 16u);
}

inline float2 unpackHalf2x16(uint p) {
    return float2(f16tof32(p & 0xFFFFu), f16tof32((p >> 16u) & 0xFFFFu));
}

inline uint packUnorm2x16(float2 v) {
    uint2 u = uint2(round(saturate(v) * 65535.0));
    return (u.x & 0xFFFFu) | ((u.y & 0xFFFFu) << 16u);
}

inline float2 unpackUnorm2x16(uint p) {
    return float2(float(p & 0xFFFFu), float((p >> 16u) & 0xFFFFu)) * (1.0 / 65535.0);
}

inline float4 unpackSnorm4x8(uint p) {
    int4 s = int4(
        int(p << 24u) >> 24,
        int(p << 16u) >> 24,
        int(p << 8u)  >> 24,
        int(p)        >> 24
    );
    return clamp(float4(s) * (1.0 / 127.0), -1.0, 1.0);
}

inline int findMSB(uint v) {
    return v == 0u ? -1 : int(firstbithigh(v));
}

inline float2 interp2(float2 v[3], float3 b) {
    return v[0] * b.x + v[1] * b.y + v[2] * b.z;
}

inline float3 interp3(float3 v[3], float3 b) {
    return v[0] * b.x + v[1] * b.y + v[2] * b.z;
}

inline float4 interp4(float4 v[3], float3 b) {
    return v[0] * b.x + v[1] * b.y + v[2] * b.z;
}

inline float3x3 inverse3x3(float3x3 m) {
    float a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
    float a10 = m[1][0], a11 = m[1][1], a12 = m[1][2];
    float a20 = m[2][0], a21 = m[2][1], a22 = m[2][2];
    float c00 = a11 * a22 - a12 * a21;
    float c01 = -(a10 * a22 - a12 * a20);
    float c02 = a10 * a21 - a11 * a20;
    float c10 = -(a01 * a22 - a02 * a21);
    float c11 = a00 * a22 - a02 * a20;
    float c12 = -(a00 * a21 - a01 * a20);
    float c20 = a01 * a12 - a02 * a11;
    float c21 = -(a00 * a12 - a02 * a10);
    float c22 = a00 * a11 - a01 * a10;
    float det = a00 * c00 + a01 * c01 + a02 * c02;
    float invDet = abs(det) > 1e-12 ? (1.0 / det) : 0.0;
    return float3x3(
        c00 * invDet, c10 * invDet, c20 * invDet,
        c01 * invDet, c11 * invDet, c21 * invDet,
        c02 * invDet, c12 * invDet, c22 * invDet
    );
}
