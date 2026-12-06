#include "lighting/accel/ray_preview.slang"

[shader("miss")]
void main(inout RayHit surface) {
    surface.distance = -1.0;
}
