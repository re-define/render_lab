//! Multi-cohort NPC role assignment across Parkour galleries, Spring footbridges, and RVO Plaza avenues.
use crate::experiments::motion::silver::contact::CitadelRole;
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::TAU;

pub(super) fn build_npc_roles(npcs: usize) -> Vec<CitadelRole> {
    let mut roles = Vec::with_capacity(npcs);
    if npcs == 0 {
        return roles;
    }

    // Cohort 1 (~20%, at least 1): Obstacle Parkour Galleries (East `x = +29m` & West `x = -29m`)
    let n_parkour = (npcs / 5).max(1);
    for i in 0..n_parkour {
        let east = i.is_multiple_of(2);
        let slot = i / 2;
        let per_side = n_parkour.div_ceil(2).max(1);
        let z_off = (slot as f32 - (per_side - 1) as f32 * 0.5) * 3.85;
        let x_base = if east { 29.0 } else { -29.0 };
        let yaw = if east {
            -std::f32::consts::FRAC_PI_2
        } else {
            std::f32::consts::FRAC_PI_2
        };
        let lane = Mat4::from_rotation_translation(
            Quat::from_rotation_y(yaw),
            Vec3::new(x_base, 0.0, z_off),
        );
        roles.push(CitadelRole::Parkour { lane });
    }

    // Cohort 2 (~20%): Spring-Footbridge Canal Crossers (`r = 9.8 m` & `r = 15.4 m` radial moat bridges)
    let rem1 = npcs - roles.len();
    let n_bridge = rem1 / 4;
    for i in 0..n_bridge {
        let radius = if i.is_multiple_of(2) { 9.8 } else { 15.4 };
        let mut a = TAU * (i as f32 + 0.25) / n_bridge.max(1) as f32;
        let (mut s, mut c) = a.sin_cos();
        if radius > 12.0 && (c * radius).abs() < 3.6 {
            let sign = if c >= 0.0 { 1.0 } else { -1.0 };
            a += sign * 0.26 * s.signum();
            (s, c) = a.sin_cos();
        }
        let lane = Mat4::from_rotation_translation(
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - a),
            Vec3::new(c * radius, 0.0, s * radius),
        );
        roles.push(CitadelRole::SpringBridge { lane });
    }

    // Cohort 3 & 4 (~60%): Intersecting Grand Plaza Promenade Avenues + UAF Upper-Body Overlay + Heterogeneous Rigs
    let rem2 = npcs - roles.len();
    for i in 0..rem2 {
        let avenue = i % 8;
        let a = TAU * avenue as f32 / 8.0;
        let (s, c) = a.sin_cos();
        let chord_r = if (i / 8).is_multiple_of(2) {
            13.5
        } else {
            27.0
        };
        let reach = if (i / 8).is_multiple_of(2) {
            15.5
        } else {
            12.5
        };
        let lane = Mat4::from_rotation_translation(
            Quat::from_rotation_y(-a),
            Vec3::new(c * chord_r, 0.0, s * chord_r),
        );
        roles.push(CitadelRole::Promenade {
            lane,
            reach,
            upper_body_overlay: i.is_multiple_of(3),
            heterogeneous_rig: i.is_multiple_of(5),
        });
    }
    roles
}
