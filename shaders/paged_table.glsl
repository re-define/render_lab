// Root entries contain immutable device addresses; page sizes count records.
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#define PAGED_TABLE(BINDING, TYPE, PAGE, ROOT, FETCH, SHIFT) \
    layout(buffer_reference, std430, buffer_reference_align=16) readonly buffer PAGE { TYPE records[]; }; \
    layout(set=0,binding=BINDING,std430) readonly buffer ROOT { PAGE pages[]; } ROOT##Table; \
    TYPE FETCH(uint index) { return ROOT##Table.pages[index >> SHIFT].records[index & ((1u << SHIFT)-1u)]; }
