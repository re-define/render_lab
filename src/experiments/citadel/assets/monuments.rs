//! Architectural and sculptural Citadel monument builders cooked into virtual-paged `.clod` archives.
use super::{CitadelSurface, sculptor::Sculptor};
use crate::scene::Mesh;
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::TAU;

pub(crate) fn build_stepped_pedestal() -> Mesh {
    use CitadelSurface::*;
    let mut s = Sculptor::with_capacity(72, 36);
    for (y, half, tag) in [
        (0.20f32, Vec3::new(1.58, 0.20, 1.58), Basalt),
        (0.82f32, Vec3::new(1.28, 0.42, 1.28), Marble),
        (1.46f32, Vec3::new(1.42, 0.22, 1.42), Gold),
    ] {
        s.tessellated_box(Mat4::from_translation(Vec3::Y * y), half, [1, 1, 1], tag);
    }
    s.mesh
}

/// Build the high-precision Astral Armillary Spire.
pub(super) fn build_astral_spire() -> Mesh {
    use CitadelSurface::*;
    let mut s = Sculptor::with_capacity(68_000, 120_000);

    let dais_profile = [
        (4.60, 0.00),
        (4.60, 0.32),
        (4.28, 0.42),
        (4.15, 0.72),
        (3.75, 0.85),
        (3.68, 1.35),
        (3.85, 1.48),
        (3.40, 1.62),
        (3.15, 2.25),
        (3.32, 2.42),
        (2.85, 2.65),
        (2.55, 2.90),
    ];
    s.lathe_fluted(Mat4::IDENTITY, &dais_profile, 96, 16, 0.055, 0.0, Marble);

    let baluster_profile = [
        (0.16, 0.0),
        (0.14, 0.12),
        (0.09, 0.28),
        (0.14, 0.55),
        (0.08, 0.88),
        (0.15, 1.05),
    ];
    for i in 0..16 {
        let a = TAU * i as f32 / 16.0;
        let pos = Vec3::new(a.cos() * 3.45, 1.48, a.sin() * 3.45);
        s.lathe_fluted(
            Mat4::from_translation(pos),
            &baluster_profile,
            24,
            8,
            0.008,
            0.0,
            Bronze,
        );
    }

    for i in 0..8 {
        let a = TAU * i as f32 / 8.0;
        let xf = Mat4::from_rotation_y(a) * Mat4::from_translation(Vec3::new(3.6, 1.15, 0.0));
        s.tessellated_box(xf, Vec3::new(0.65, 1.05, 0.26), [4, 6, 3], Porphyry);
    }

    let center_y = 6.8;
    for i in 0..4 {
        let yaw = TAU * i as f32 / 4.0 + std::f32::consts::FRAC_PI_4;
        let xf = Mat4::from_translation(Vec3::Y * center_y)
            * Mat4::from_rotation_y(yaw)
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        s.torus_engraved(xf, 3.85, 0.16, 128, 24, 32, 0.025, Bronze, Gold);
    }

    let rings = [
        (3.55, 0.14, [0.18, 0.0, 0.12], 160, 32, 72, Gold, Sapphire),
        (3.05, 0.12, [-0.42, 0.55, 0.25], 148, 30, 60, Bronze, Gold),
        (2.55, 0.11, [0.68, 1.10, -0.35], 136, 28, 48, Gold, Jade),
        (
            2.05,
            0.095,
            [-0.85, 1.85, 0.48],
            128,
            26,
            36,
            Sapphire,
            Gold,
        ),
        (
            1.52,
            0.085,
            [0.35, 2.40, -0.78],
            112,
            24,
            24,
            Gold,
            Porphyry,
        ),
    ];
    for (mr, nr, euler, maj, min, teeth, main_t, trim_t) in rings {
        let rot = Quat::from_euler(glam::EulerRot::XYZ, euler[0], euler[1], euler[2]);
        let xf = Mat4::from_scale_rotation_translation(Vec3::ONE, rot, Vec3::Y * center_y);
        s.torus_engraved(xf, mr, nr, maj, min, teeth, 0.024, main_t, trim_t);
    }

    s.torus_engraved(
        Mat4::from_translation(Vec3::Y * center_y),
        4.02,
        0.13,
        160,
        28,
        96,
        0.02,
        Basalt,
        Gold,
    );

    let spire_profile = [
        (0.28, 2.80),
        (0.22, 4.50),
        (0.55, 6.20),
        (0.78, 6.80),
        (0.55, 7.40),
        (0.20, 9.20),
        (0.46, 10.65),
        (0.32, 11.10),
        (0.18, 12.60),
        (0.03, 14.40),
    ];
    s.lathe_fluted(Mat4::IDENTITY, &spire_profile, 72, 12, 0.025, 1.0, Gold);
    s.mesh
}

/// Build the Grand Corinthian Colonnade Arch.
pub(super) fn build_corinthian_arch() -> Mesh {
    use CitadelSurface::*;
    let mut s = Sculptor::with_capacity(56_000, 98_000);

    let shaft_profile = [
        (0.78, 0.00),
        (0.78, 0.42),
        (0.68, 0.52),
        (0.72, 0.66),
        (0.60, 0.78),
        (0.64, 0.90),
        (0.54, 1.02),
        (0.53, 2.60),
        (0.49, 4.20),
        (0.46, 5.15),
        (0.52, 5.26),
        (0.48, 5.34),
        (0.66, 5.68),
        (0.76, 5.82),
    ];
    for sx in [-3.1f32, 3.1f32] {
        let col_pos = Vec3::new(sx, 0.0, 0.0);
        s.tessellated_box(
            Mat4::from_translation(col_pos + Vec3::Y * 0.22),
            Vec3::new(0.92, 0.22, 0.92),
            [4, 2, 4],
            Basalt,
        );
        s.lathe_fluted(
            Mat4::from_translation(col_pos),
            &shaft_profile,
            144,
            24,
            0.032,
            0.0,
            Marble,
        );
        for (tier, count, y_off, rad, leaf_h) in
            [(0, 8, 5.32f32, 0.53f32, 0.26f32), (1, 8, 5.52, 0.61, 0.28)]
        {
            for k in 0..count {
                let a = TAU * (k as f32 + 0.5 * tier as f32) / count as f32;
                let p = col_pos + Vec3::new(a.cos() * rad, y_off, a.sin() * rad);
                let leaf_xf = Mat4::from_translation(p)
                    * Mat4::from_rotation_y(-a)
                    * Mat4::from_rotation_z(-0.38);
                s.lathe_fluted(
                    leaf_xf,
                    &[(0.09, 0.0), (0.12, leaf_h * 0.45), (0.04, leaf_h)],
                    18,
                    5,
                    0.012,
                    0.0,
                    Gold,
                );
            }
        }
        s.tessellated_box(
            Mat4::from_translation(col_pos + Vec3::Y * 5.90),
            Vec3::new(0.84, 0.10, 0.84),
            [4, 2, 4],
            Limestone,
        );
    }

    let arch_y = 5.95;
    let arch_segs = 72u32;
    let depth_segs = 12u32;
    let half_depth = 0.82f32;
    let r_inner = 2.32f32;
    let r_outer = 3.88f32;
    for i in 0..arch_segs {
        let a0 = std::f32::consts::PI * i as f32 / arch_segs as f32;
        let a1 = std::f32::consts::PI * (i + 1) as f32 / arch_segs as f32;
        let am = 0.5 * (a0 + a1);
        let is_coffer = i % 3 == 1;
        let r_soffit = if is_coffer { r_inner + 0.11 } else { r_inner };
        let soffit_tag = if is_coffer { Porphyry } else { Marble };
        for d in 0..depth_segs {
            let z0 = -half_depth + 2.0 * half_depth * d as f32 / depth_segs as f32;
            let z1 = -half_depth + 2.0 * half_depth * (d + 1) as f32 / depth_segs as f32;
            let in_coffer_z = is_coffer && (2..depth_segs - 2).contains(&d);
            let ri = if in_coffer_z { r_soffit } else { r_inner };
            let tag = if in_coffer_z { soffit_tag } else { Marble };
            let p00 = Vec3::new(a0.cos() * ri, arch_y + a0.sin() * ri, z0);
            let p10 = Vec3::new(a1.cos() * ri, arch_y + a1.sin() * ri, z0);
            let p11 = Vec3::new(a1.cos() * ri, arch_y + a1.sin() * ri, z1);
            let p01 = Vec3::new(a0.cos() * ri, arch_y + a0.sin() * ri, z1);
            let n0 = Vec3::new(-a0.cos(), -a0.sin(), 0.0);
            let n1 = Vec3::new(-a1.cos(), -a1.sin(), 0.0);
            let v0 = s.push_vertex(p00, n0, tag, d as f32 / depth_segs as f32);
            let v1 = s.push_vertex(p10, n1, tag, d as f32 / depth_segs as f32);
            let v2 = s.push_vertex(p11, n1, tag, (d + 1) as f32 / depth_segs as f32);
            let v3 = s.push_vertex(p01, n0, tag, (d + 1) as f32 / depth_segs as f32);
            s.push_quad(v0, v3, v2, v1);

            let q00 = Vec3::new(a0.cos() * r_outer, arch_y + a0.sin() * r_outer, z0);
            let q10 = Vec3::new(a1.cos() * r_outer, arch_y + a1.sin() * r_outer, z0);
            let q11 = Vec3::new(a1.cos() * r_outer, arch_y + a1.sin() * r_outer, z1);
            let q01 = Vec3::new(a0.cos() * r_outer, arch_y + a0.sin() * r_outer, z1);
            let u0 = s.push_vertex(q00, -n0, Limestone, 0.0);
            let u1 = s.push_vertex(q10, -n1, Limestone, 0.0);
            let u2 = s.push_vertex(q11, -n1, Limestone, 1.0);
            let u3 = s.push_vertex(q01, -n0, Limestone, 1.0);
            s.push_quad(u0, u1, u2, u3);
        }
        for (z, nz, flip) in [(-half_depth, -Vec3::Z, false), (half_depth, Vec3::Z, true)] {
            let ring_tag = if i.is_multiple_of(4) { Gold } else { Marble };
            let fi0 = s.push_vertex(
                Vec3::new(a0.cos() * r_inner, arch_y + a0.sin() * r_inner, z),
                nz,
                ring_tag,
                0.0,
            );
            let fi1 = s.push_vertex(
                Vec3::new(a1.cos() * r_inner, arch_y + a1.sin() * r_inner, z),
                nz,
                ring_tag,
                0.0,
            );
            let fo1 = s.push_vertex(
                Vec3::new(a1.cos() * r_outer, arch_y + a1.sin() * r_outer, z),
                nz,
                ring_tag,
                1.0,
            );
            let fo0 = s.push_vertex(
                Vec3::new(a0.cos() * r_outer, arch_y + a0.sin() * r_outer, z),
                nz,
                ring_tag,
                1.0,
            );
            if flip {
                s.push_quad(fi0, fo0, fo1, fi1);
            } else {
                s.push_quad(fi0, fi1, fo1, fo0);
            }
        }
        if is_coffer {
            let boss_p = Vec3::new(
                am.cos() * (r_inner + 0.07),
                arch_y + am.sin() * (r_inner + 0.07),
                0.0,
            );
            let boss_xf = Mat4::from_translation(boss_p)
                * Mat4::from_rotation_z(am + std::f32::consts::FRAC_PI_2);
            s.lathe_fluted(
                boss_xf,
                &[(0.12, 0.0), (0.09, 0.05), (0.02, 0.09)],
                16,
                6,
                0.015,
                0.0,
                Gold,
            );
        }
    }

    s.tessellated_box(
        Mat4::from_translation(Vec3::Y * 9.95),
        Vec3::new(4.35, 0.24, 0.96),
        [16, 2, 4],
        Marble,
    );
    for d in -14..=14 {
        for sz in [0.88f32, -0.88f32] {
            s.tessellated_box(
                Mat4::from_translation(Vec3::new(d as f32 * 0.28, 9.64, sz)),
                Vec3::new(0.08, 0.09, 0.09),
                [1, 1, 1],
                Gold,
            );
        }
    }
    let wing_baluster = [
        (0.11, 0.0),
        (0.08, 0.14),
        (0.13, 0.38),
        (0.07, 0.68),
        (0.11, 0.82),
    ];
    for side in [-1.0f32, 1.0f32] {
        s.tessellated_box(
            Mat4::from_translation(Vec3::new(side * 4.75, 0.18, 0.0)),
            Vec3::new(0.95, 0.18, 0.36),
            [4, 2, 2],
            Limestone,
        );
        s.tessellated_box(
            Mat4::from_translation(Vec3::new(side * 4.75, 1.24, 0.0)),
            Vec3::new(0.98, 0.08, 0.38),
            [4, 2, 2],
            Marble,
        );
        for k in 0..5 {
            let x = side * (4.05 + k as f32 * 0.35);
            s.lathe_fluted(
                Mat4::from_translation(Vec3::new(x, 0.36, 0.0)),
                &wing_baluster,
                20,
                6,
                0.008,
                0.0,
                Marble,
            );
        }
    }
    s.mesh
}

/// Build the Helical Runic Obelisk.
pub(super) fn build_runic_obelisk() -> Mesh {
    use CitadelSurface::*;
    let mut s = Sculptor::with_capacity(40_000, 72_000);

    let base_profile = [
        (1.45, 0.00),
        (1.45, 0.28),
        (1.22, 0.40),
        (1.18, 0.85),
        (1.30, 0.96),
        (0.98, 1.15),
        (0.86, 1.40),
    ];
    s.lathe_fluted(Mat4::IDENTITY, &base_profile, 64, 8, 0.03, 0.0, Basalt);

    let mut shaft_profile = Vec::with_capacity(65);
    for i in 0..=64 {
        let t = i as f32 / 64.0;
        let y = 1.40 + 5.05 * t;
        let r = 0.78 * (1.0 - 0.62 * t) + 0.025 * (t * TAU * 4.0).sin();
        shaft_profile.push((r, y));
    }
    s.lathe_fluted(Mat4::IDENTITY, &shaft_profile, 144, 12, 0.042, 1.5, Jade);
    s.lathe_fluted(
        Mat4::IDENTITY,
        &[(0.32, 6.45), (0.24, 6.72), (0.015, 7.35)],
        48,
        8,
        0.01,
        0.0,
        Gold,
    );

    s.helix_tube([1.50, 6.35], [0.96, 0.44], 0.055, 2.25, 0.0, 220, 20, Gold);
    s.helix_tube(
        [1.50, 6.35],
        [0.96, 0.44],
        0.048,
        -2.25,
        std::f32::consts::PI,
        220,
        20,
        Bronze,
    );

    for (y, r, tilt) in [(3.4, 1.18, 0.26f32), (5.2, 0.88, -0.31f32)] {
        let xf = Mat4::from_translation(Vec3::Y * y) * Mat4::from_rotation_x(tilt);
        s.torus_engraved(xf, r, 0.055, 96, 20, 32, 0.014, Gold, Sapphire);
    }
    s.mesh
}

/// Sanctuary Brazier & Astral Sundial Shrine used across regional `WorldIndex` tiles.
pub(super) fn build_sanctuary_shrine() -> Mesh {
    use CitadelSurface::*;
    let mut s = Sculptor::with_capacity(18_000, 32_000);
    s.tessellated_box(
        Mat4::from_translation(Vec3::Y * 0.22),
        Vec3::new(0.72, 0.22, 0.72),
        [6, 2, 6],
        Basalt,
    );
    s.lathe_fluted(
        Mat4::IDENTITY,
        &[
            (0.62, 0.44),
            (0.42, 0.72),
            (0.34, 1.55),
            (0.74, 1.98),
            (0.82, 2.24),
            (0.56, 2.42),
            (0.18, 2.75),
        ],
        96,
        16,
        0.032,
        0.20,
        Marble,
    );
    for (tilt, r, tag) in [
        (0.0f32, 0.80f32, Gold),
        (0.46, 0.64, Bronze),
        (-0.52, 0.50, Jade),
    ] {
        let xf = Mat4::from_translation(Vec3::Y * 2.28) * Mat4::from_rotation_z(tilt);
        s.torus_engraved(xf, r, 0.052, 96, 22, 28, 0.014, tag, Sapphire);
    }
    s.mesh
}

/// High-relief Corinthian Tympanum & Astrolabe Medallion mounted on Spires, Arches & Obelisks.
pub(super) fn build_relief_medallion() -> Mesh {
    use CitadelSurface::*;
    let mut s = Sculptor::with_capacity(16_000, 28_000);
    s.tessellated_box(
        Mat4::from_translation(Vec3::new(0.0, 0.0, -0.06)),
        Vec3::new(0.92, 0.92, 0.06),
        [8, 8, 2],
        Limestone,
    );
    let face_z = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
    s.torus_engraved(face_z, 0.78, 0.088, 112, 24, 24, 0.022, Gold, Sapphire);
    s.torus_engraved(face_z, 0.52, 0.055, 96, 20, 16, 0.016, Bronze, Porphyry);
    s.lathe_fluted(
        face_z,
        &[(0.46, 0.0), (0.38, 0.12), (0.22, 0.24), (0.04, 0.36)],
        84,
        14,
        0.028,
        0.45,
        Gold,
    );
    s.mesh
}
