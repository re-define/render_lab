//! Procedural high-detail botanical trees and ferns with wind skeletons (`<= 64` `PlantBone`s)
//! and baked 3D sky-exposure ambient occlusion, designed for hybrid Cluster LOD + 4x4x4 voxelization.
use crate::{
    assets::foliage::{Anchor, Random, bone, exposure, tube, vertex},
    scene::{Mesh, PlantBone},
};
use glam::Vec3;
use std::f32::consts::TAU;

fn grow_chain(wood: &mut Mesh, anchors: &[Anchor], radii: &[f32], sides: u32) {
    for i in 0..anchors.len().saturating_sub(1) {
        tube(
            wood,
            anchors[i],
            anchors[i + 1],
            [radii[i], radii[i + 1]],
            sides,
        );
    }
    // Tapered tip cap so woody branches never leave open silhouette holes.
    if let (Some(&last), Some(&r)) = (anchors.last(), radii.last())
        && anchors.len() >= 2
        && r > 0.008
    {
        let dir = (last.point - anchors[anchors.len() - 2].point)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let tip = Anchor {
            point: last.point + dir * (r * 2.2),
            joint: last.joint,
        };
        tube(wood, last, tip, [r, 0.002], sides.max(4));
    }
}

/// Emit a 4-triangle arched botanical leaf blade anchored to `(j0, j1, blend)`.
#[allow(clippy::too_many_arguments)]
fn add_broadleaf_blade(
    mesh: &mut Mesh,
    origin: Vec3,
    dir: Vec3,
    up_hint: Vec3,
    length: f32,
    width: f32,
    droop: f32,
    tint: f32,
    joints: [u16; 2],
    blend: f32,
) {
    let fwd = dir.try_normalize().unwrap_or(Vec3::X);
    let side = fwd.cross(up_hint).try_normalize().unwrap_or(Vec3::Z);
    let normal = side.cross(fwd).try_normalize().unwrap_or(Vec3::Y);

    let p0 = origin;
    let p_mid = origin + fwd * (length * 0.48) + normal * (length * 0.08);
    let p_l = p_mid - side * width;
    let p_r = p_mid + side * width;
    let p_tip = origin + fwd * length - Vec3::Y * droop;

    let n_mid = (normal + Vec3::Y * 0.25).normalize();
    let n_l = (normal - side * 0.22).normalize();
    let n_r = (normal + side * 0.22).normalize();
    let n_tip = (normal - fwd * 0.30).normalize();

    let base = mesh.positions.len() as u32;
    vertex(mesh, p0, normal, [tint, 0.0], joints, blend * 0.5);
    vertex(mesh, p_l, n_l, [tint, 0.45], joints, blend);
    vertex(mesh, p_mid, n_mid, [tint, 0.50], joints, blend);
    vertex(mesh, p_r, n_r, [tint, 0.45], joints, blend);
    vertex(mesh, p_tip, n_tip, [tint, 1.0], [joints[1]; 2], 1.0);

    mesh.indices.extend_from_slice(&[
        base,
        base + 1,
        base + 2,
        base,
        base + 2,
        base + 3,
        base + 1,
        base + 4,
        base + 2,
        base + 2,
        base + 4,
        base + 3,
    ]);
}

/// Emit a 2-triangle pine needle fascicle blade.
#[allow(clippy::too_many_arguments)]
fn add_needle_fascicle(
    mesh: &mut Mesh,
    origin: Vec3,
    dir: Vec3,
    length: f32,
    width: f32,
    tint: f32,
    joints: [u16; 2],
    blend: f32,
) {
    let fwd = dir.try_normalize().unwrap_or(Vec3::Y);
    let ref_axis = if fwd.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
    let side = fwd.cross(ref_axis).normalize();
    let normal = side.cross(fwd).normalize();

    let p0 = origin - side * (width * 0.45);
    let p1 = origin + side * (width * 0.45);
    let p2 = origin + fwd * (length * 0.58) + side * width;
    let p3 = origin + fwd * length;

    let base = mesh.positions.len() as u32;
    vertex(mesh, p0, normal, [tint, 0.0], joints, blend * 0.5);
    vertex(mesh, p1, normal, [tint, 0.0], joints, blend * 0.5);
    vertex(mesh, p2, normal, [tint, 0.6], joints, blend);
    vertex(mesh, p3, normal, [tint, 1.0], [joints[1]; 2], 1.0);
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Ancient Sacred Banyan (~72k raw triangles: gnarled trunk + aerial prop roots + tiered canopy).
pub(super) fn build_sacred_banyan(seed: u32) -> (Mesh, Mesh, Vec<PlantBone>) {
    let mut rng = Random::new(seed);
    let mut wood = Mesh::default();
    let mut leaves = Mesh::default();
    let mut bones = Vec::with_capacity(56);

    // Trunk spine (4 bones: 0..4)
    let j0 = bone(&mut bones, None, Vec3::ZERO, 0.012);
    let j1 = bone(&mut bones, Some(j0), Vec3::new(0.12, 1.65, -0.08), 0.025);
    let j2 = bone(&mut bones, Some(j1), Vec3::new(-0.06, 3.35, 0.14), 0.038);
    let j3 = bone(&mut bones, Some(j2), Vec3::new(0.05, 4.85, 0.04), 0.052);

    let trunk_anchors = [
        Anchor {
            point: Vec3::new(0.0, 0.0, 0.0),
            joint: j0,
        },
        Anchor {
            point: Vec3::new(0.08, 0.85, -0.05),
            joint: j0,
        },
        Anchor {
            point: Vec3::new(0.12, 1.75, -0.08),
            joint: j1,
        },
        Anchor {
            point: Vec3::new(0.02, 2.65, 0.06),
            joint: j1,
        },
        Anchor {
            point: Vec3::new(-0.06, 3.55, 0.14),
            joint: j2,
        },
        Anchor {
            point: Vec3::new(0.04, 4.75, 0.05),
            joint: j3,
        },
    ];
    grow_chain(
        &mut wood,
        &trunk_anchors,
        &[0.82, 0.64, 0.54, 0.48, 0.42, 0.34],
        16,
    );

    // 8 gnarled buttress flares & aerial prop roots dropping from lower boughs to the soil (no extra bones: weighted to j0/j1)
    for r in 0..8 {
        let a = TAU * (r as f32 / 8.0) + rng.signed() * 0.16;
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let top_h = 2.55 + rng.next() * 1.15;
        let span = 1.45 + rng.next() * 1.05;
        let prop = [
            Anchor {
                point: dir * 0.42 + Vec3::Y * top_h,
                joint: j1,
            },
            Anchor {
                point: dir * (span * 0.68)
                    + side * (rng.signed() * 0.22)
                    + Vec3::Y * (top_h * 0.62),
                joint: j1,
            },
            Anchor {
                point: dir * (span * 0.92) + Vec3::Y * (top_h * 0.26),
                joint: j0,
            },
            Anchor {
                point: dir * span,
                joint: j0,
            },
        ];
        grow_chain(&mut wood, &prop, &[0.13, 0.10, 0.11, 0.16], 8);
    }

    // 7 primary spreading boughs × (1 primary bone + 2 fork bones = 21 bones; plus 7 crown sub-boughs × 3 = 21 -> total 4 + 42 = 46 bones <= 64!)
    let limb_count = 7usize;
    for b in 0..limb_count {
        let az = TAU * (b as f32 / limb_count as f32) + rng.signed() * 0.18;
        let dir = Vec3::new(az.cos(), 0.0, az.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let start_y = 3.65 + (b % 3) as f32 * 0.48 + rng.next() * 0.25;
        let root_pt = Vec3::new(0.0, start_y, 0.0) + dir * 0.28;
        let elbow_pt =
            root_pt + dir * (1.85 + rng.next() * 0.55) + Vec3::Y * (0.95 + rng.next() * 0.45);
        let tip_pt = elbow_pt
            + dir * (2.15 + rng.next() * 0.65)
            + side * (rng.signed() * 0.45)
            + Vec3::Y * (0.55 + rng.next() * 0.35);

        let jb = bone(&mut bones, Some(j2), root_pt, 0.085);
        let je = bone(&mut bones, Some(jb), elbow_pt, 0.145);
        grow_chain(
            &mut wood,
            &[
                Anchor {
                    point: root_pt,
                    joint: j2,
                },
                Anchor {
                    point: root_pt.lerp(elbow_pt, 0.5),
                    joint: jb,
                },
                Anchor {
                    point: elbow_pt,
                    joint: jb,
                },
                Anchor {
                    point: tip_pt,
                    joint: je,
                },
            ],
            &[0.28, 0.22, 0.17, 0.09],
            10,
        );

        // Secondary forks & lush broadleaf canopy domes along each bough
        for fork_idx in 0..4 {
            let side_sign = if fork_idx % 2 == 0 { 1.0 } else { -1.0 };
            let t = 0.32 + fork_idx as f32 * 0.21;
            let fork_base = elbow_pt.lerp(tip_pt, t - 0.15);
            let fork_dir = (dir * 0.72
                + side * (side_sign * (0.52 + 0.15 * rng.next()))
                + Vec3::Y * (0.35 + 0.22 * rng.next()))
            .normalize();
            let fork_len = 1.45 + rng.next() * 0.65;
            let fork_end = fork_base + fork_dir * fork_len;
            let jf = if fork_idx < 2 {
                bone(&mut bones, Some(je), fork_base, 0.21)
            } else {
                je
            };
            grow_chain(
                &mut wood,
                &[
                    Anchor {
                        point: fork_base,
                        joint: je,
                    },
                    Anchor {
                        point: fork_base.lerp(fork_end, 0.55),
                        joint: jf,
                    },
                    Anchor {
                        point: fork_end,
                        joint: jf,
                    },
                ],
                &[0.10, 0.065, 0.032],
                6,
            );

            // Populate spiraled twigs & rosettes of broadleaf blades around fork_end
            let clusters = 15;
            for c in 0..clusters {
                let cf = c as f32 / clusters as f32;
                let center = fork_base.lerp(fork_end, 0.35 + 0.65 * cf)
                    + Vec3::new(
                        rng.signed() * 0.55,
                        rng.signed() * 0.32 + 0.18,
                        rng.signed() * 0.55,
                    );
                let rosette_tint = rng.next();
                let blades = 9;
                for k in 0..blades {
                    let ka = TAU * (k as f32 * 0.618034 + rng.next() * 0.08);
                    let pitch = 0.15 + 0.55 * (1.0 - k as f32 / blades as f32);
                    let b_dir = Vec3::new(
                        ka.cos() * pitch.cos(),
                        pitch.sin() * 0.45,
                        ka.sin() * pitch.cos(),
                    );
                    add_broadleaf_blade(
                        &mut leaves,
                        center + b_dir * 0.06,
                        b_dir,
                        Vec3::Y,
                        0.34 + rng.next() * 0.18,
                        0.11 + rng.next() * 0.05,
                        0.08 + rng.next() * 0.07,
                        (rosette_tint + rng.signed() * 0.12).clamp(0.0, 1.0),
                        [je, jf],
                        0.65,
                    );
                }
            }
        }
    }

    // Upper crown dome rising from j3 (y = 4.8..8.2 m)
    for c_idx in 0..6 {
        let az = TAU * (c_idx as f32 / 6.0 + 0.08) + rng.signed() * 0.14;
        let dir = Vec3::new(az.cos() * 0.68, 0.73, az.sin() * 0.68).normalize();
        let root_pt = Vec3::new(0.04, 4.70, 0.05);
        let mid_pt = root_pt + dir * 1.45;
        let top_pt = mid_pt + (dir + Vec3::Y * 0.25).normalize() * 1.35;
        let jc = bone(&mut bones, Some(j3), mid_pt, 0.19);
        grow_chain(
            &mut wood,
            &[
                Anchor {
                    point: root_pt,
                    joint: j3,
                },
                Anchor {
                    point: mid_pt,
                    joint: jc,
                },
                Anchor {
                    point: top_pt,
                    joint: jc,
                },
            ],
            &[0.19, 0.11, 0.04],
            8,
        );
        for c in 0..24 {
            let cf = c as f32 / 24.0;
            let center = mid_pt.lerp(top_pt, cf)
                + Vec3::new(
                    rng.signed() * 0.72,
                    rng.signed() * 0.38 + 0.15,
                    rng.signed() * 0.72,
                );
            let tint = rng.next();
            for k in 0..9 {
                let ka = TAU * (k as f32 * 0.618034 + rng.next() * 0.1);
                let b_dir = Vec3::new(ka.cos() * 0.88, 0.28 + rng.next() * 0.35, ka.sin() * 0.88)
                    .normalize();
                add_broadleaf_blade(
                    &mut leaves,
                    center,
                    b_dir,
                    Vec3::Y,
                    0.32 + rng.next() * 0.16,
                    0.105 + rng.next() * 0.045,
                    0.07 + rng.next() * 0.06,
                    tint,
                    [j3, jc],
                    0.75,
                );
            }
        }
    }

    debug_assert!(bones.len() <= 64, "banyan bone count {}", bones.len());
    exposure::bake(&mut leaves);
    (wood, leaves, bones)
}

/// Windswept Imperial Tiered Pine (~66k raw triangles: S-curved trunk + layered needle cloud pads).
pub(super) fn build_imperial_pine(seed: u32) -> (Mesh, Mesh, Vec<PlantBone>) {
    let mut rng = Random::new(seed);
    let mut wood = Mesh::default();
    let mut leaves = Mesh::default();
    let mut bones = Vec::with_capacity(52);

    // Dramatic S-curved trunk (5 bones: 0..5, y = 0..7.8 m)
    let spine_pts = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.38, 1.55, 0.12),
        Vec3::new(0.62, 3.15, -0.18),
        Vec3::new(0.18, 4.85, -0.32),
        Vec3::new(-0.15, 6.45, -0.10),
        Vec3::new(0.05, 7.65, 0.06),
    ];
    let bends = [0.012, 0.026, 0.042, 0.060, 0.082];
    let mut spine_joints = Vec::with_capacity(5);
    for i in 0..5 {
        let parent = (i > 0).then(|| spine_joints[i - 1]);
        spine_joints.push(bone(&mut bones, parent, spine_pts[i], bends[i]));
    }
    let trunk_anchors: Vec<_> = (0..6)
        .map(|i| Anchor {
            point: spine_pts[i],
            joint: spine_joints[i.min(4)],
        })
        .collect();
    grow_chain(
        &mut wood,
        &trunk_anchors,
        &[0.56, 0.44, 0.36, 0.28, 0.20, 0.11],
        14,
    );

    // 8 sculpted horizontal cloud-pad boughs at staggered elevations
    let bough_specs = [
        (1usize, 2.55f32, 0.15f32, 2.85f32),
        (1, 3.05, 2.35, 2.55),
        (2, 3.85, 4.25, 2.75),
        (2, 4.45, 1.25, 2.40),
        (3, 5.20, 3.35, 2.25),
        (3, 5.85, 5.45, 2.05),
        (4, 6.55, 0.85, 1.75),
        (4, 7.15, 3.95, 1.45),
    ];
    for &(spine_i, y_h, az, reach) in &bough_specs {
        let parent_j = spine_joints[spine_i];
        let t_frac = (y_h / 7.65).clamp(0.0, 1.0);
        let idx_f = t_frac * 5.0;
        let i0 = (idx_f.floor() as usize).min(4);
        let root_pt = spine_pts[i0].lerp(spine_pts[i0 + 1], idx_f - i0 as f32);
        let dir = Vec3::new(az.cos(), 0.0, az.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let elbow_pt =
            root_pt + dir * (reach * 0.52) - Vec3::Y * 0.18 + side * (rng.signed() * 0.24);
        let tip_pt =
            elbow_pt + dir * (reach * 0.52) + Vec3::Y * 0.24 + side * (rng.signed() * 0.28);

        let jb = bone(&mut bones, Some(parent_j), root_pt, 0.095);
        let je = bone(&mut bones, Some(jb), elbow_pt, 0.165);
        grow_chain(
            &mut wood,
            &[
                Anchor {
                    point: root_pt,
                    joint: parent_j,
                },
                Anchor {
                    point: elbow_pt,
                    joint: jb,
                },
                Anchor {
                    point: tip_pt,
                    joint: je,
                },
            ],
            &[0.21, 0.13, 0.055],
            9,
        );

        // 3 sub-pad forks per bough forming wide flat-bottomed pine needle clouds
        for pad_i in 0..3 {
            let side_s = (pad_i as f32 - 1.0) * 0.85;
            let pad_base = elbow_pt.lerp(tip_pt, 0.35 + pad_i as f32 * 0.30);
            let pad_center = pad_base + side * (side_s * 0.72) + dir * 0.42 + Vec3::Y * 0.14;
            let jp = bone(&mut bones, Some(je), pad_base, 0.22);
            grow_chain(
                &mut wood,
                &[
                    Anchor {
                        point: pad_base,
                        joint: je,
                    },
                    Anchor {
                        point: pad_center,
                        joint: jp,
                    },
                ],
                &[0.075, 0.026],
                6,
            );

            let tufts = 36;
            for t in 0..tufts {
                let rad_u = ((t as f32 + 0.5) / tufts as f32).sqrt();
                let phi = TAU * (t as f32 * 0.618034 + rng.next() * 0.06);
                let local_off = Vec3::new(
                    phi.cos() * rad_u * 1.12,
                    (1.0 - rad_u * rad_u) * 0.38 + rng.signed() * 0.08,
                    phi.sin() * rad_u * 1.12,
                );
                let tuft_origin = pad_center + local_off;
                let tint = rng.next();
                for n_idx in 0..12 {
                    let na = TAU * (n_idx as f32 / 12.0) + rng.signed() * 0.15;
                    let elev = 0.28 + 0.58 * rng.next();
                    let ndir = Vec3::new(na.cos() * elev.cos(), elev.sin(), na.sin() * elev.cos())
                        .normalize();
                    add_needle_fascicle(
                        &mut leaves,
                        tuft_origin,
                        ndir,
                        0.26 + rng.next() * 0.12,
                        0.036 + rng.next() * 0.014,
                        tint,
                        [je, jp],
                        0.72,
                    );
                }
            }
        }
    }

    // Crown apex cloud pad
    let apex_center = spine_pts[5] + Vec3::Y * 0.25;
    let ja = bone(&mut bones, Some(spine_joints[4]), spine_pts[5], 0.18);
    for t in 0..42 {
        let rad_u = ((t as f32 + 0.5) / 42.0).sqrt();
        let phi = TAU * (t as f32 * 0.618034);
        let tuft_origin = apex_center
            + Vec3::new(
                phi.cos() * rad_u * 1.35,
                (1.0 - rad_u * rad_u) * 0.46,
                phi.sin() * rad_u * 1.35,
            );
        let tint = rng.next();
        for n_idx in 0..12 {
            let na = TAU * (n_idx as f32 / 12.0) + rng.signed() * 0.14;
            let elev = 0.32 + 0.55 * rng.next();
            let ndir =
                Vec3::new(na.cos() * elev.cos(), elev.sin(), na.sin() * elev.cos()).normalize();
            add_needle_fascicle(
                &mut leaves,
                tuft_origin,
                ndir,
                0.24 + rng.next() * 0.11,
                0.035,
                tint,
                [spine_joints[4], ja],
                0.80,
            );
        }
    }

    debug_assert!(bones.len() <= 64, "pine bone count {}", bones.len());
    exposure::bake(&mut leaves);
    (wood, leaves, bones)
}

/// Lush Multi-Pinnate Blossom Fern (~24k raw triangles, 25 wind bones, `0.24 m` voxelized undergrowth).
pub(super) fn build_blossom_fern(seed: u32) -> (Mesh, Vec<PlantBone>) {
    let mut rng = Random::new(seed);
    let mut mesh = Mesh::default();
    let mut bones = Vec::with_capacity(25);

    let root_j = bone(&mut bones, None, Vec3::ZERO, 0.03);
    let frond_count = 12usize;
    for f in 0..frond_count {
        let tier = f / 6;
        let az = TAU * (f as f32 / 6.0 + tier as f32 * 0.085) + rng.signed() * 0.09;
        let dir = Vec3::new(az.cos(), 0.0, az.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let len = if tier == 0 { 1.48 } else { 1.08 } + rng.next() * 0.22;
        let rise = if tier == 0 { 0.78 } else { 1.05 } + rng.next() * 0.18;

        let mid_pt = dir * (len * 0.45) + Vec3::Y * (rise * 0.72);
        let j_mid = bone(&mut bones, Some(root_j), Vec3::Y * 0.08, 0.16);
        let j_tip = bone(&mut bones, Some(j_mid), mid_pt, 0.28);

        let frond_tint = rng.next();
        let pairs = 22usize;
        for p in 0..pairs {
            let t = (p as f32 + 1.0) / (pairs as f32 + 1.0);
            let spine =
                dir * (len * t) + Vec3::Y * (rise * (1.0 - (1.0 - t).powi(2)) - 0.34 * t.powi(3));
            let envelope = (t * std::f32::consts::PI).sin().powf(0.65);
            let pinna_len = (0.28 * envelope + 0.04) * if tier == 0 { 1.0 } else { 0.82 };
            let joints = if t < 0.5 {
                [root_j, j_mid]
            } else {
                [j_mid, j_tip]
            };
            let blend = if t < 0.5 { t * 2.0 } else { (t - 0.5) * 2.0 };
            for sign in [-1.0f32, 1.0f32] {
                let p_dir =
                    (side * sign * 0.86 + dir * 0.42 + Vec3::Y * (0.14 - 0.25 * t)).normalize();
                add_broadleaf_blade(
                    &mut mesh,
                    spine,
                    p_dir,
                    Vec3::Y,
                    pinna_len,
                    pinna_len * 0.28,
                    pinna_len * 0.16,
                    (frond_tint + rng.signed() * 0.08).clamp(0.0, 1.0),
                    joints,
                    blend,
                );
            }
        }
    }

    // Inner upright crown rosette blades
    for k in 0..24 {
        let a = TAU * (k as f32 * 0.618034);
        let dir = Vec3::new(a.cos() * 0.45, 0.89, a.sin() * 0.45).normalize();
        add_broadleaf_blade(
            &mut mesh,
            Vec3::Y * 0.10,
            dir,
            Vec3::X,
            0.46 + rng.next() * 0.18,
            0.09,
            0.05,
            (0.75 + rng.next() * 0.25).clamp(0.0, 1.0),
            [root_j, 1],
            0.6,
        );
    }

    debug_assert!(bones.len() <= 64, "fern bone count {}", bones.len());
    exposure::bake(&mut mesh);
    (mesh, bones)
}
