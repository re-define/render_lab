#pragma once

// Included after the cluster scene and stream feedback bindings.
inline void requestClusterGroup(Asset asset, Instance obj, Group group, View view) {
    uint unit = group.level >> 9u;
    if (unit == 0u) return;

    float distance = clusterDistance(asset, obj, group.sphere, view);
    float threshold = max(foliageLod(obj) ? view.foliage.x : view.settings.x, 1e-4);
    float pixelsPerUnit = (obj.params.z * view.eyeFocal.w) / distance;
    float ratio = group.error * pixelsPerUnit / threshold;
    if (ratio < 0.35) return;

    // Encode footprint separately: finest groups can carry a saturated error.
    // Quantize in logarithmic steps and slightly favor still-visible resident
    // groups so small camera changes do not churn pages at the budget boundary.
    float radius = isActorSkeleton(obj)
        ? clusterTightWorldSphere(asset, obj, group.sphere).w
        : group.sphere.w * obj.params.z;
    float footprint = radius * view.eyeFocal.w / (distance + radius);
    if ((group.level & GROUP_RESIDENT) != 0u) footprint *= 1.33;
    uint coverage = uint(clamp(log2(1.0 + footprint) * 8.0, 0.0, 32767.0));
    uint severity = uint(clamp(log2(1.0 + ratio) * 8.0, 0.0, 255.0));
    float refineAt = foliageLod(obj) ? 0.82 : 1.0;
    uint visibleBenefit = uint(ratio >= refineAt) << 23u;
    requestStreamUnit(unit - 1u, 1u, visibleBenefit | (coverage << 8u) | severity);
}
