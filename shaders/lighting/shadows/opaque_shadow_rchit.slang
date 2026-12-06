// Opaque visibility rays skip closest hit. Only the miss shader changes their payload.
[shader("closesthit")]
void main(inout uint payload, in BuiltInTriangleIntersectionAttributes attribs) {}
