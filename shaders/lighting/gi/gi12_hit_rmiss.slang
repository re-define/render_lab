#include "lighting/accel/scene_ray_hit.slang"

[shader("miss")]
void main(inout SceneRayHit result) {
    result.material = 0xffffffffu;
}
