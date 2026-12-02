layout(set=0,binding=RESTIR_CONFIG,std430) readonly buffer RestirConfig {
    vec4 reprojection; // .xy: previous minus current jitter in render pixels; .z: screen pre-trace max distance (m)
    uvec4 options; // sampling mode, point lights, initial candidates, reference samples
    uvec4 viewport;
    vec4 controls; // exposure, denoiser, light normalization, indirect estimator
    vec4 canopySky; // summed diffuse sky irradiance of active scene lights, linear RGB
    mat4 viewProjection; // current camera view-projection for short-range screen-space ray march
    ivec4 worldVoxelOrigin; // wrapped (region_origin * 200) for rebase-invariant 0.16m GI-1.2 world cells
};
#define screenSize viewport.xy

uint indexAt(uvec2 xy) { return xy.y*screenSize.x+xy.x; }
bool inScreen(ivec2 xy) {
    return all(greaterThanEqual(xy,ivec2(0))) && all(lessThan(xy,ivec2(screenSize)));
}
