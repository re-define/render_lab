//! General-purpose receiver-driven Virtual Shadow Map (VSM) clipmaps for proxy and triangle casters.
pub mod interface;
mod regional;
pub use interface::{
    NullShadowAlgorithm, RegionalVsmShadowAlgorithm, ShadowAlgorithm, SkinnedVsmShadowAlgorithm,
};

pub(in crate::render) fn prewarm(shaders: &mut Vec<crate::rdg::Shader>) {
    use crate::{rdg::Shader, render::spirv};
    shaders.extend([
        Shader::Compute(spirv!("vsm_mark.comp")),
        Shader::Compute(spirv!("vsm_actor_mark.comp")),
        Shader::Compute(spirv!("vsm_allocate.comp")),
        Shader::Compute(spirv!("vsm_clear.comp")),
        Shader::Compute(spirv!("vsm_skin_bounds.comp")),
        Shader::Compute(spirv!("vsm_skin_jobs.comp")),
        Shader::Compute(spirv!("vsm_raster_skinned.comp")),
        Shader::Compute(spirv!("vsm_raster.comp")),
        Shader::Compute(spirv!("skinned_vsm_resolve.comp")),
        Shader::Compute(spirv!("skinned_vsm_mask.comp")),
        Shader::Compute(spirv!("regional_vsm_resolve.comp")),
        Shader::Compute(spirv!("regional_vsm_mask.comp")),
        Shader::Compute(spirv!("shadow_mask_combine.comp")),
    ]);
}

mod skinned;
#[cfg(test)]
mod tests;

pub(crate) use regional::receiver_only;
pub use regional::{REGIONAL_VSM, RegionalVsmSettings, ShadowCasters};
pub use skinned::{SKINNED_VSM, SkinnedVsmSettings};

use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, Mat4, Snapshot, spirv as spv},
};
use Access::{
    ComputeRead as R, ComputeReadWrite as RW, ComputeSample as SAMPLE, ComputeWrite as W,
};
use anyhow::{Context, Result};
use glam::{IVec2, Vec2, Vec3};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Casters {
    All,
    Skinned,
    Proxies,
}

pub const LEVELS: usize = 5;
pub const GRID: usize = 8;
pub const TILE: usize = 64;
pub use crate::streaming::settings::VSM_PHYSICAL_SLOTS as SLOTS;
pub const PAGES: usize = LEVELS * GRID * GRID;
/// Mark an instance as a receiver when another representation already owns its sun shadow.
pub use crate::scene::keys::RECEIVER_ONLY;

/// Keep VSM page coordinates anchored across small floating-origin rebases to avoid cache flushes.
#[derive(Default)]
pub(super) struct VsmAnchor(Option<[i64; 2]>);
impl VsmAnchor {
    pub(super) fn resolve(&mut self, origin: [i64; 2]) -> ([i64; 2], Vec3, bool) {
        let (anchor, reset) = match self.0 {
            Some(a) if origin[0].abs_diff(a[0]) <= 512 && origin[1].abs_diff(a[1]) <= 512 => {
                (a, false)
            }
            _ => (*self.0.insert(origin), true),
        };
        (
            anchor,
            crate::scene::regions::cell_offset(origin, anchor),
            reset,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VsmConfig {
    pub sun_direction: Vec3,
    pub base_metres: f32,
    pub history_seed: u64,
    pub max_updates: u32,
}

impl Default for VsmConfig {
    fn default() -> Self {
        Self {
            sun_direction: Vec3::new(-0.35, 0.82, 0.51).normalize(),
            base_metres: 2.0,
            history_seed: 0x5653_4d00_0000_0000,
            max_updates: crate::streaming::settings::EMBEDDED.vsm_updates,
        }
    }
}

impl VsmConfig {
    /// Include the outer clipmap's page snapping margin when requesting skinned casters.
    pub(crate) fn caster_coverage(self) -> crate::render::geometry::CasterCoverage {
        crate::render::geometry::CasterCoverage {
            basis: self.light_space(),
            half_width: self.page_width(LEVELS - 1) * (GRID as f32 * 0.5 + 1.5),
        }
    }
    pub fn light_space(self) -> Mat4 {
        let dir = self.sun_direction.normalize_or_zero();
        let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        Mat4::look_to_rh(Vec3::ZERO, -dir, up)
    }

    pub fn page_width(self, level: usize) -> f32 {
        self.base_metres * (1 << level) as f32
    }

    pub fn page_xy(self, p: Vec2, level: usize) -> IVec2 {
        (p / self.page_width(level)).floor().as_ivec2()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VirtualShadowMap {
    pub frame: Resource,
    pub table: Resource,
    pub pool: Resource,
}

/// Receiver policy determines the shader and its counter ABI. Both paths consume the same map.
pub(crate) enum SunReceivers {
    Skinned { height_range: [f32; 2] },
    Regional { counters: Resource },
}

impl VirtualShadowMap {
    /// Emit a pre-shading per-pixel linear `[0, 1]` directional sun shadow mask (`f32[]`) so
    /// material shaders modulate direct sunlight only without darkening GI, IBL, or emissives.
    pub(crate) fn resolve_mask(
        self,
        g: &mut FrameGraph,
        snapshot: &Snapshot,
        ids: Resource,
        depth: Resource,
        receivers: SunReceivers,
    ) -> Resource {
        let count = snapshot.extent[0] as usize * snapshot.extent[1] as usize;
        let mask = g.local_buffer("Directional VSM shadow mask", count.max(1) * 4);
        let mut bindings = vec![
            (ids, SAMPLE),
            (depth, SAMPLE),
            (mask, W),
            (self.frame, R),
            (self.table, R),
            (self.pool, R),
        ];
        let (phase, name, shader, push): (_, _, &'static [u8], Vec<u8>) = match receivers {
            SunReceivers::Skinned { height_range } => (
                PassPhase::Lighting,
                "Resolve dynamic VSM sun shadow mask",
                spv!("skinned_vsm_mask.comp"),
                bytemuck::bytes_of(&height_range).to_vec(),
            ),
            SunReceivers::Regional { counters } => {
                bindings.push((counters, RW));
                (
                    PassPhase::Lighting,
                    "Resolve streamed sun shadow mask",
                    spv!("regional_vsm_mask.comp"),
                    Vec::new(),
                )
            }
        };
        g.pass_in(
            phase,
            name,
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(shader),
                    bindings,
                    push,
                },
                groups: [
                    snapshot.extent[0].div_ceil(8),
                    snapshot.extent[1].div_ceil(8),
                    1,
                ],
            },
        );
        mask
    }

    pub(crate) fn resolve(
        self,
        g: &mut FrameGraph,
        snapshot: &Snapshot,
        layers: crate::render::SceneLayers,
        receivers: SunReceivers,
    ) {
        let mut bindings = vec![
            (layers.ids, SAMPLE),
            (layers.depth, SAMPLE),
            (layers.color, RW),
            (self.frame, R),
            (self.table, R),
            (self.pool, R),
        ];
        let (phase, name, shader, push): (_, _, &'static [u8], Vec<u8>) = match receivers {
            SunReceivers::Skinned { height_range } => (
                PassPhase::Shade,
                "Apply dynamic VSM sun shadows",
                spv!("skinned_vsm_resolve.comp"),
                bytemuck::bytes_of(&height_range).to_vec(),
            ),
            SunReceivers::Regional { counters } => {
                bindings.push((counters, RW));
                (
                    PassPhase::Lighting,
                    "Resolve streamed sun shadows",
                    spv!("regional_vsm_resolve.comp"),
                    Vec::new(),
                )
            }
        };
        g.pass_in(
            phase,
            name,
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(shader),
                    bindings,
                    push,
                },
                groups: [
                    snapshot.extent[0].div_ceil(8),
                    snapshot.extent[1].div_ceil(8),
                    1,
                ],
            },
        );
    }
}

#[derive(Default)]
pub(crate) struct Bin {
    pub members: Vec<u32>,
    pub revision: u32,
}

pub(in crate::render) fn dispatch_vsm_compute(
    g: &mut FrameGraph,
    name: &str,
    shader: &'static [u8],
    bindings: &[(Resource, Access)],
    groups: [u32; 3],
) {
    g.pass_in(
        PassPhase::Lighting,
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings: bindings.to_vec(),
                push: vec![],
            },
            groups,
        },
    );
}

pub(in crate::render) struct VsmCore {
    pub frame: Resource,
    pub requests: Resource,
    pub table: Resource,
    pub dirty: Resource,
    pub args: Resource,
    pub stats: Resource,
    pub tags: Resource,
    pub pool: Resource,
}

impl VsmCore {
    pub fn prepare_anchored(
        g: &mut FrameGraph,
        s: &Snapshot,
        cfg: VsmConfig,
        generation: u64,
        stats: Option<Resource>,
        world_offset: Vec3,
    ) -> Self {
        let basis = cfg.light_space();
        let world_to_sun = basis * Mat4::from_translation(world_offset);
        let center = basis
            .transform_point3(s.camera.eye() + world_offset)
            .truncate();
        let mut frame = bytemuck::bytes_of(&world_to_sun.to_cols_array()).to_vec();
        frame.extend(bytemuck::bytes_of(
            &s.view_projection().inverse().to_cols_array(),
        ));
        for level in 0..LEVELS {
            let origin = cfg.page_xy(center, level) - IVec2::splat(GRID as i32 / 2);
            frame.extend(bytemuck::bytes_of(&[
                origin.x,
                origin.y,
                cfg.page_width(level).to_bits() as i32,
                0,
            ]));
        }
        let remaining = s
            .stream_limits
            .shadow_updates_per_view
            .saturating_sub(g.shadows.shadow_updates_reserved);
        let updates = cfg.max_updates.min(remaining);
        g.shadows.shadow_updates_reserved += updates;
        frame.extend(bytemuck::bytes_of(&[
            GRID as u32,
            TILE as u32,
            SLOTS as u32,
            updates,
        ]));
        frame.extend(bytemuck::bytes_of(&[center.x, center.y, 0., 0.]));
        let frame = g.input("Directional shadow clipmaps", frame);
        let requests = g.input(
            "Visible virtual shadow pages",
            vec![0; PAGES.div_ceil(32) * 4],
        );
        let table = g.local_buffer("Virtual shadow page table", PAGES * 4);
        let dirty = g.local_buffer("Dirty virtual shadow pages", SLOTS * 8);
        let args = g.input("Shadow page indirect commands", vec![0; 24]);
        let stats = stats.unwrap_or_else(|| g.input("VSM internal counters", vec![0; 116]));
        for r in [requests, args, stats] {
            g.prefer_local_buffer(r);
        }
        let key = cfg.history_seed ^ generation.rotate_left(1);
        let tags = g.geometry_history("Physical shadow page identities", key, SLOTS * 16);
        let pool = g.geometry_history("Physical shadow depths", key ^ 1, SLOTS * TILE * TILE * 4);
        Self {
            frame,
            requests,
            table,
            dirty,
            args,
            stats,
            tags,
            pool,
        }
    }

    pub fn mark_receivers(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        (depth, actor): (Resource, Option<Resource>),
    ) {
        let mut inputs = vec![(self.frame, R), (self.requests, RW), (depth, SAMPLE)];
        let mark_shader: &'static [u8] = if let Some(actor) = actor {
            inputs.push((actor, SAMPLE));
            spv!("vsm_actor_mark.comp")
        } else {
            spv!("vsm_mark.comp")
        };
        dispatch_vsm_compute(
            g,
            "VSM mark receivers",
            mark_shader,
            &inputs,
            [s.extent[0].div_ceil(8), s.extent[1].div_ceil(8), 1],
        );
    }

    pub fn allocate_and_clear(&self, g: &mut FrameGraph, bins: Resource) {
        dispatch_vsm_compute(
            g,
            "VSM allocate physical pages",
            spv!("vsm_allocate.comp"),
            &[
                (self.frame, R),
                (self.requests, R),
                (bins, R),
                (self.tags, RW),
                (self.table, W),
                (self.dirty, W),
                (self.args, W),
                (self.stats, RW),
            ],
            [1, 1, 1],
        );
        g.pass_in(
            PassPhase::Lighting,
            "VSM clear dirty pages",
            Op::ComputeIndirect {
                program: Dispatch {
                    shader: Shader::Compute(spv!("vsm_clear.comp")),
                    bindings: vec![(self.frame, R), (self.dirty, R), (self.pool, RW)],
                    push: vec![],
                },
                args: self.args,
                offset: 0,
            },
        );
    }

    pub fn output(&self) -> VirtualShadowMap {
        VirtualShadowMap {
            frame: self.frame,
            table: self.table,
            pool: self.pool,
        }
    }
}

#[derive(Default)]
pub(crate) struct ShadowFrame {
    pub(crate) shadow_updates_reserved: u32,
    pub(crate) shadow_proxy_pages: usize,
}
