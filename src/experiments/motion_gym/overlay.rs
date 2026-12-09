//! 3D debug gizmo overlay (`PassPhase::Overlay`) for `motion-gym`:
//! visualizes Motion Warping targets/arcs, obstacle probe rays, velocity vector, and capsule bounds.

use super::controller::{GymActorTelemetry, shared_state};
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, Snapshot, SnapshotComponent, SnapshotContext, SnapshotValue},
};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use std::sync::Arc;

pub const SETTING: &str = "lab.motion_gym";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSegment {
    p0p1: [f32; 4],
    color_rgba: u32,
    width: f32,
    pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMarker {
    pos: [f32; 2],
    radius: f32,
    color_rgba: u32,
}

struct GymOverlayMarker;

pub(in crate::experiments) const OVERLAY: crate::experiments::VisibilityOverlay =
    crate::experiments::VisibilityOverlay {
        component: SnapshotComponent {
            key: SETTING,
            copy_setting: true,
            prepare_deformation: None,
            related_settings: &[],
            extract: Some(extract_overlay),
        },
        draw: draw_overlay,
    };

fn extract_overlay(_ctx: &mut SnapshotContext<'_>) -> Result<Option<SnapshotValue>> {
    Ok(Some(Arc::new(GymOverlayMarker)))
}

const fn rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

fn draw_overlay(
    graph: &mut FrameGraph,
    snapshot: &Snapshot,
    _visibility: Resource,
    color: Resource,
) -> Result<()> {
    if snapshot
        .scene
        .derived::<GymOverlayMarker>(SETTING)
        .is_none()
    {
        return Ok(());
    }
    let st = shared_state();
    let (enabled, focus, active_warps): (bool, Option<GymActorTelemetry>, Vec<GymActorTelemetry>) = {
        let Ok(guard) = st.read() else {
            return Ok(());
        };
        let focus = guard
            .focus_actor
            .and_then(|id| guard.actors.get(&id).cloned());
        let active_warps = guard
            .actors
            .values()
            .filter(|a| a.apex_target.is_some() || a.active_warp_name.is_some())
            .take(6)
            .cloned()
            .collect();
        (guard.debug_overlay, focus, active_warps)
    };
    if !enabled || (focus.is_none() && active_warps.is_empty()) {
        return Ok(());
    }

    let display = graph.output_extent();
    let extent = Vec2::new(display[0] as f32, display[1] as f32);
    let vp = snapshot.view_projection();
    let project = |p: Vec3| -> Option<Vec2> {
        let clip = vp * p.extend(1.0);
        (clip.is_finite() && clip.w > 0.05 && clip.z >= 0.0)
            .then(|| (clip.truncate().truncate() / clip.w * 0.5 + 0.5) * extent)
    };

    let mut segs: Vec<GpuSegment> = Vec::with_capacity(96);
    let mut marks: Vec<GpuMarker> = Vec::with_capacity(24);

    let mut push_line = |a: Vec3, b: Vec3, col: u32, width: f32| {
        if let (Some(p0), Some(p1)) = (project(a), project(b)) {
            segs.push(GpuSegment {
                p0p1: [p0.x, p0.y, p1.x, p1.y],
                color_rgba: col,
                width,
                pad: [0.0; 2],
            });
        }
    };
    let mut push_mark = |p: Vec3, radius: f32, col: u32| {
        if let Some(sp) = project(p) {
            marks.push(GpuMarker {
                pos: [sp.x, sp.y],
                radius,
                color_rgba: col,
            });
        }
    };

    let cyan = rgba(56, 214, 255, 240);
    let green = rgba(74, 222, 128, 240);
    let amber = rgba(251, 191, 36, 220);
    let violet = rgba(192, 132, 252, 210);
    let red = rgba(248, 113, 113, 210);

    // 1. Focused Player capsule wireframe, velocity vector, and obstacle probe rays.
    if let Some(actor) = &focus {
        let waist = actor.position + Vec3::Y * 0.85;
        if actor.velocity.length() > 0.1 {
            let vel_col = if actor.gravity_scale < 0.6 {
                cyan
            } else {
                green
            };
            push_line(waist, waist + actor.velocity * 0.35, vel_col, 2.0);
        }

        let r = 0.20f32;
        let h = 1.45f32;
        let ring_n = 8usize;
        for y_off in [0.04f32, h] {
            for i in 0..ring_n {
                let a0 = std::f32::consts::TAU * i as f32 / ring_n as f32;
                let a1 = std::f32::consts::TAU * ((i + 1) % ring_n) as f32 / ring_n as f32;
                let p0 = actor.position + Vec3::new(a0.cos() * r, y_off, a0.sin() * r);
                let p1 = actor.position + Vec3::new(a1.cos() * r, y_off, a1.sin() * r);
                push_line(p0, p1, violet, 1.2);
            }
        }
        for side in [Vec3::X * r, Vec3::NEG_X * r, Vec3::Z * r, Vec3::NEG_Z * r] {
            push_line(
                actor.position + side + Vec3::Y * 0.04,
                actor.position + side + Vec3::Y * h,
                violet,
                1.1,
            );
        }

        for ray in &actor.probe_rays {
            push_line(ray.origin, ray.end, if ray.hit { amber } else { red }, 1.2);
        }
    }

    // 2. Active Motion Warping targets + planned arcs (Player & live showcase NPCs).
    for actor in &active_warps {
        if let Some(apex) = actor.apex_target {
            push_mark(apex, 8.0, cyan);
            let mut prev = actor.position + Vec3::Y * 0.08;
            for step in 1..=6 {
                let t = step as f32 / 6.0;
                let p = actor.position.lerp(apex, t)
                    + Vec3::Y * (0.14 * (std::f32::consts::PI * t).sin());
                push_line(prev, p, cyan, 1.8);
                prev = p;
            }
            if let Some(land) = actor.land_target {
                push_mark(land, 9.0, green);
                let mut prev = apex;
                for step in 1..=6 {
                    let t = step as f32 / 6.0;
                    let p =
                        apex.lerp(land, t) + Vec3::Y * (0.10 * (std::f32::consts::PI * t).sin());
                    push_line(prev, p, green, 1.8);
                    prev = p;
                }
            }
        }
    }

    if segs.is_empty() && marks.is_empty() {
        return Ok(());
    }

    let seg_count = segs.len() as u32;
    let mark_count = marks.len() as u32;
    if segs.is_empty() {
        segs.push(GpuSegment::zeroed());
    }
    if marks.is_empty() {
        marks.push(GpuMarker::zeroed());
    }

    let seg_buf = graph.input("Gym overlay segments", bytemuck::cast_slice(&segs).to_vec());
    let mark_buf = graph.input("Gym overlay markers", bytemuck::cast_slice(&marks).to_vec());
    let push: [u32; 4] = [display[0], display[1], seg_count, mark_count];

    graph.pass_in(
        PassPhase::Overlay,
        "Motion Gym debug overlay",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/motion_gym_overlay.comp.spv"
                ))),
                bindings: vec![
                    (color, Access::ComputeReadWrite),
                    (seg_buf, Access::ComputeRead),
                    (mark_buf, Access::ComputeRead),
                ],
                push: bytemuck::cast_slice(&push).to_vec(),
            },
            groups: [display[0].div_ceil(8), display[1].div_ceil(8), 1],
        },
    );
    Ok(())
}
