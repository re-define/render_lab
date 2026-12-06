#pragma once
#include "common/math.slang"

// Root entries contain immutable 64-bit device addresses (uint2); page sizes count records.
#define PAGED_TABLE(BINDING, TYPE, PAGE, ROOT, FETCH, SHIFT) \
    [[vk::binding(BINDING, 0)]] StructuredBuffer<uint2> ROOT##Table; \
    inline TYPE FETCH(uint index) { \
        TYPE* page = (TYPE*)packU64(ROOT##Table[index >> SHIFT]); \
        return page[index & ((1u << SHIFT) - 1u)]; \
    }
