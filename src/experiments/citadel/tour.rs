//! Smooth 30-second cinematic camera tour probing every subsystem of the Citadel scene.
use crate::render::Camera;
use glam::Vec3;

pub use crate::config::builtin_presets::CITADEL_SECONDS as DURATION;

#[derive(Clone, Copy)]
struct Keyframe {
    t: f32,
    eye: Vec3,
    target: Vec3,
}

const KEYFRAMES: &[Keyframe] = &[
    // 0.00: Shot 1 — High Sanctuary Approach over streamed outer estate & voxelized groves
    Keyframe {
        t: 0.00,
        eye: Vec3::new(52.0, 32.0, 84.0),
        target: Vec3::new(0.0, 6.5, 0.0),
    },
    // 0.16: Descending toward the Corinthian Colonnade Ring & Imperial Jade / Gilded Bronze Dragons
    Keyframe {
        t: 0.16,
        eye: Vec3::new(26.0, 9.5, 48.0),
        target: Vec3::new(4.0, 4.2, 12.0),
    },
    // 0.32: Shot 2 — Passing close beside Colonnade Arch reliefs (GPU 64 KiB fine page stream!) & Dragon Guardians
    Keyframe {
        t: 0.32,
        eye: Vec3::new(21.5, 4.0, 25.5),
        target: Vec3::new(12.5, 2.8, 12.0),
    },
    // 0.48: Shot 3 — East Parkour Gallery: Ballistic Gap Jump, Palm-Braced Rail Vault, Duck & Hand-IK Console
    Keyframe {
        t: 0.48,
        eye: Vec3::new(35.5, 3.6, 8.5),
        target: Vec3::new(27.5, 1.3, -2.5),
    },
    // 0.64: Shot 4 — Kinetic Rigid-Body Chute + Spring Trampoline Pads + Cascade Waterfall & Spring Footbridges
    Keyframe {
        t: 0.64,
        eye: Vec3::new(26.5, 5.2, -16.5),
        target: Vec3::new(14.5, 1.5, -16.0),
    },
    // 0.80: Shot 5 — Eye-level sweep through the dense Plaza RVO Crowd, UAF Overlays & Rotating Turntable Carousels
    Keyframe {
        t: 0.80,
        eye: Vec3::new(9.5, 2.5, -18.5),
        target: Vec3::new(-4.5, 1.5, 2.0),
    },
    // 0.90: Ascending orbital arc around the West Moat & Obelisks, keeping the Central Spire & Ferns cleanly framed
    Keyframe {
        t: 0.90,
        eye: Vec3::new(-19.5, 11.5, 7.5),
        target: Vec3::new(0.0, 4.8, 0.0),
    },
    // 1.00: Shot 6 — Rising past the 16 HDR Emissive Runic Obelisks & Spinning Celestial Rings to Sunset Panorama
    Keyframe {
        t: 1.00,
        eye: Vec3::new(-32.0, 21.0, 38.0),
        target: Vec3::new(0.0, 7.2, 0.0),
    },
];

fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

pub fn camera(progress: f32) -> Camera {
    let t = progress.clamp(0.0, 1.0);
    let last = KEYFRAMES.len() - 1;
    let seg = KEYFRAMES
        .windows(2)
        .position(|w| t <= w[1].t)
        .unwrap_or(last - 1);
    let k0 = KEYFRAMES[seg.saturating_sub(1)];
    let k1 = KEYFRAMES[seg];
    let k2 = KEYFRAMES[(seg + 1).min(last)];
    let k3 = KEYFRAMES[(seg + 2).min(last)];
    let span = (k2.t - k1.t).max(1e-5);
    let u = ((t - k1.t) / span).clamp(0.0, 1.0);

    let eye = catmull_rom(k0.eye, k1.eye, k2.eye, k3.eye, u);
    let target = catmull_rom(k0.target, k1.target, k2.target, k3.target, u);
    let arm = eye - target;
    let dist = arm.length().max(0.5);
    Camera {
        target,
        distance: dist,
        pitch: (arm.y / dist).clamp(-0.98, 0.98).asin(),
        yaw: arm.x.atan2(arm.z),
        near_floor: 0.12,
    }
}
