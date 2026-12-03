//! Smooth multi-biome camera route (`x = 560 -> 3,960 m`, crossing 3 automatic `1,024 m`
//! floating-origin rebases):
//! 1. Pilgrim Highway crowd, market crates, skinned wardens & Western Roadside Kinetic Cascade
//! 2. High-altitude ascent over emerald mountain lakes, hybrid-voxel groves & 2.8 km skyline spires
//! 3. Sweeping orbit around a Foothill Astral Sanctuary Temple & Stanford Dragon Guardians
//! 4. Low-altitude skim across the Great Mirror Lake (`(3450, 236)`)
//! 5. Finale arrival at the Eastern Kinetic Cascade Plaza, bouncing springs & rotating carousels
use super::terrain;
use crate::render::Camera;
use glam::Vec3;

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * t * (t * (t * 6. - 15.) + 10.)
}

const WAYPOINTS: [(f32, [f32; 3], [f32; 3]); 8] = [
    // 0.00: Overlooking Pilgrim Highway & Western Kinetic Meadow approach
    (0.00, [560.0, 5.2, 15.2], [625.0, 2.8, 17.5]),
    // 0.14: Close-up pass alongside Western Roadside Kinetic Cascade, Dragon Guardians & Wardens
    (0.14, [748.0, 5.8, 22.0], [784.0, 3.2, 41.5]),
    // 0.30: High-altitude panorama above Emerald Lake 1, pine/banyan valleys & peak spires
    (0.30, [1320.0, 86.0, 68.0], [1560.0, 18.0, 195.0]),
    // 0.45: Ridgeline cruise looking across the vast valley & distant settlements
    (0.45, [2180.0, 108.0, 44.0], [2620.0, 26.0, -45.0]),
    // 0.62: Swooping orbit around Foothill Astral Sanctuary Temple #4 at (2880, -100)
    (0.62, [2842.0, 16.5, -56.0], [2882.0, 6.2, -100.0]),
    // 0.78: Low-altitude skim across the Great Mirror Lake at (3450, 236, r=132)
    (0.78, [3365.0, 7.5, 178.0], [3515.0, 3.0, 232.0]),
    // 0.90: Rejoining the bustling Pilgrim Highway & triumphal arch approach
    (0.90, [3790.0, 7.2, 23.0], [3890.0, 3.0, 17.5]),
    // 1.00: Framing the Eastern Roadside Kinetic Cascade, bouncing springs, carousels & crowd
    (1.00, [3924.0, 6.4, 21.5], [3962.0, 2.8, 41.5]),
];

fn sample_track(progress: f32) -> (Vec3, Vec3) {
    let t = progress.clamp(0., 1.);
    for pair in WAYPOINTS.windows(2) {
        let (t0, e0, l0) = pair[0];
        let (t1, e1, l1) = pair[1];
        if t <= t1 {
            let u = smooth((t - t0) / (t1 - t0).max(1e-5));
            return (
                Vec3::from(e0).lerp(Vec3::from(e1), u),
                Vec3::from(l0).lerp(Vec3::from(l1), u),
            );
        }
    }
    let (_, e, l) = *WAYPOINTS.last().unwrap();
    (Vec3::from(e), Vec3::from(l))
}

fn surface_floor(x: f32, z: f32) -> f32 {
    terrain::height(x, z).max(terrain::WATER_Y)
}

pub fn camera(progress: f32) -> Camera {
    let (mut eye, mut target) = sample_track(progress);
    let floor = surface_floor(eye.x, eye.z);
    if eye.y < floor + 2.4 {
        let lift = floor + 2.4 - eye.y;
        eye.y += lift;
        target.y += lift * 0.5;
    }
    let target_floor = surface_floor(target.x, target.z);
    if target.y < target_floor + 0.6 {
        target.y = target_floor + 0.6;
    }
    let arm = eye - target;
    let dist = arm.length().max(0.5);
    Camera {
        target,
        distance: dist,
        pitch: (arm.y / dist).clamp(-0.99, 0.99).asin(),
        yaw: arm.x.atan2(arm.z),
        near_floor: 0.14,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tour_maintains_ground_and_lake_clearance_across_four_sectors() {
        let first = camera(0.);
        let last = camera(1.);
        assert!(last.eye().x - first.eye().x > 3300.);
        let mut peak_y = 0.0f32;
        for i in 0..=1800 {
            let cam = camera(i as f32 / 1800.);
            let eye = cam.eye();
            assert!(eye.is_finite() && cam.target.is_finite());
            let floor = surface_floor(eye.x, eye.z);
            assert!(
                eye.y >= floor + 2.35,
                "camera clipped terrain/water at sample {i}: eye={eye:?}, floor={floor}"
            );
            peak_y = peak_y.max(eye.y);
        }
        assert!(
            peak_y > 80.,
            "aerial segment should climb above 80 m, got {peak_y}"
        );
    }
}
