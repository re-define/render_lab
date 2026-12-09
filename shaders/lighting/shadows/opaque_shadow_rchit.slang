// Closest-hit shader records exact occluder distance (metres) for NRD SIGMA contact hardening;
// binary occlusion queries set RAY_FLAG_SKIP_CLOSEST_HIT_SHADER so this adds zero cost to local lights.
[shader("closesthit")]
void main(inout float hitDist, in BuiltInTriangleIntersectionAttributes attribs) {
    hitDist = RayTCurrent();
}
