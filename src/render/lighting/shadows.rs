//! General-purpose receiver-driven Virtual Shadow Map (VSM) clipmaps for proxy and triangle casters.
mod regional;

pub(in crate::render) fn prewarm(shaders: &mut Vec<crate::rdg::Shader>) {
    use crate::{rdg::Shader, render::spirv};
    shaders.extend([
        Shader::Compute(spirv!("vsm_mark.comp")),
        Shader::Compute(spirv!("vsm_actor_mark.comp")),
        Shader::Compute(spirv!("vsm_allocate.comp")),
        Shader::Compute(spirv!("vsm_clear.comp")),
        Shader::Compute(spirv!("vsm_raster_triangles.comp")),
        Shader::Compute(spirv!("vsm_raster_region.comp")),
        Shader::Compute(spirv!("city_vsm_resolve.comp")),
        Shader::Compute(spirv!("city_vsm_resolve_hdr.comp")),
        Shader::Compute(spirv!("regional_vsm_resolve.comp")),
        Shader::Compute(spirv!("regional_vsm_resolve_hdr.comp")),
    ]);
}

#[cfg(test)]
mod tests;
mod triangles;

pub use regional::{REGIONAL_VSM, RegionalVsmSettings};
pub(crate) use regional::{RegionalCasters, receiver_only};
pub use triangles::TriangleCasters;

use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, Mat4, Snapshot, spirv as spv},
    scene::regions::ProxySet,
};
use Access::{
    ComputeRead as R, ComputeReadWrite as RW, ComputeSample as SAMPLE, ComputeWrite as W,
};
use anyhow::{Context, Result};
use glam::{IVec2, Vec2, Vec3};
use std::{collections::BTreeMap, sync::Arc};

pub const LEVELS: usize = 5;
pub const GRID: usize = 8;
pub const TILE: usize = 64;
pub use crate::streaming::settings::VSM_PHYSICAL_SLOTS as SLOTS;
pub const PAGES: usize = LEVELS * GRID * GRID;
/// Mark an instance as a receiver when another representation already owns its sun shadow.
pub const RECEIVER_ONLY: &str = "engine.vsm.receiver_only";

pub type PageKey = (usize, i32, i32);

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
    Skinned,
    Regional { counters: Resource },
}

impl VirtualShadowMap {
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
            (layers.color.resource, RW),
            (self.frame, R),
            (self.table, R),
            (self.pool, R),
        ];
        let hdr = layers.color.encoding == crate::render::post::ColorEncoding::LinearRgba32;
        let (phase, name, shader): (_, _, &'static [u8]) = match receivers {
            SunReceivers::Skinned => (
                PassPhase::Shade,
                "Apply dynamic VSM sun shadows",
                if hdr {
                    spv!("city_vsm_resolve_hdr.comp")
                } else {
                    spv!("city_vsm_resolve.comp")
                },
            ),
            SunReceivers::Regional { counters } => {
                bindings.push((counters, RW));
                (
                    PassPhase::Lighting,
                    "Resolve streamed sun shadows",
                    if hdr {
                        spv!("regional_vsm_resolve_hdr.comp")
                    } else {
                        spv!("regional_vsm_resolve.comp")
                    },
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
                    push: vec![],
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

pub(in crate::render) fn bin_footprint(
    cfg: VsmConfig,
    bins: &mut BTreeMap<PageKey, Bin>,
    min: Vec2,
    max: Vec2,
    member: u32,
) {
    for level in 0..LEVELS {
        let lo = cfg.page_xy(min, level);
        let hi = cfg.page_xy(max, level);
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                bins.entry((level, x, y)).or_default().members.push(member);
            }
        }
    }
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
        mut on_level: impl FnMut(usize, IVec2),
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
            on_level(level, origin);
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
        g.prefer_local_buffer(pool);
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

pub(in crate::render) struct CasterSource<'a> {
    pub bins_map: &'a BTreeMap<PageKey, Bin>,
    pub vertices_bytes: &'a Arc<[u8]>,
    pub resident_vertices: bool,
    pub raster_shader: &'static [u8],
}

pub(in crate::render) fn install_vsm_passes(
    g: &mut FrameGraph,
    s: &Snapshot,
    cfg: VsmConfig,
    generation: u64,
    source: CasterSource<'_>,
    depths: (Resource, Option<Resource>),
    stats: Option<Resource>,
) -> VirtualShadowMap {
    install_vsm_passes_anchored(g, s, cfg, generation, Vec3::ZERO, source, depths, stats)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::render) fn install_vsm_passes_anchored(
    g: &mut FrameGraph,
    s: &Snapshot,
    cfg: VsmConfig,
    generation: u64,
    world_offset: Vec3,
    source: CasterSource<'_>,
    depths: (Resource, Option<Resource>),
    stats: Option<Resource>,
) -> VirtualShadowMap {
    let mut bins = Vec::with_capacity(PAGES);
    let mut indices = Vec::<u32>::new();
    let core = VsmCore::prepare_anchored(
        g,
        s,
        cfg,
        generation,
        stats,
        world_offset,
        |level, origin| {
            for y in 0..GRID {
                for x in 0..GRID {
                    let mut row = [indices.len() as u32, 0, 0, 0];
                    if let Some(bin) =
                        source
                            .bins_map
                            .get(&(level, origin.x + x as i32, origin.y + y as i32))
                    {
                        row[1] = bin.members.len() as u32;
                        row[2] = bin.revision;
                        indices.extend(&bin.members);
                    }
                    bins.push(row);
                }
            }
        },
    );
    if indices.is_empty() {
        indices.push(0);
    }
    let bins = g.input(
        "Virtual shadow caster ranges",
        bytemuck::cast_slice(&bins).to_vec(),
    );
    let members = g.input(
        "Virtual shadow caster indices",
        bytemuck::cast_slice(&indices).to_vec(),
    );
    let vertices = if source.resident_vertices {
        g.pinned_input(
            "Directional shadow caster vertices",
            source.vertices_bytes.clone(),
        )
    } else {
        g.frame_input(
            "Directional shadow caster vertices",
            source.vertices_bytes.clone(),
        )
    };
    core.mark_receivers(g, s, depths);
    core.allocate_and_clear(g, bins);
    g.pass_in(
        PassPhase::Lighting,
        "VSM rasterize dirty pages",
        Op::ComputeIndirect {
            program: Dispatch {
                shader: Shader::Compute(source.raster_shader),
                bindings: vec![
                    (core.frame, R),
                    (core.dirty, R),
                    (bins, R),
                    (members, R),
                    (vertices, R),
                    (core.pool, RW),
                ],
                push: vec![],
            },
            args: core.args,
            offset: 12,
        },
    );
    core.output()
}

/// Octahedron proxy casters for streamed vegetation canopies.
pub struct ProxyCasters {
    cfg: VsmConfig,
    proxies: Option<(ProxySet, [i64; 2], u64)>,
    trees: Vec<(u64, Mat4)>,
    vertices: Arc<[u8]>,
    pub(crate) bins: BTreeMap<PageKey, Bin>,
    pub(crate) revision: u32,
}

impl Default for ProxyCasters {
    fn default() -> Self {
        Self::new(VsmConfig::default())
    }
}

impl ProxyCasters {
    pub fn new(cfg: VsmConfig) -> Self {
        Self {
            cfg,
            proxies: None,
            trees: Vec::new(),
            vertices: Arc::from([]),
            bins: BTreeMap::new(),
            revision: 0,
        }
    }

    /// Page revisions depend on every intersecting caster, including trees outside the main frustum.
    pub fn refresh(&mut self, proxies: &ProxySet, mesh: u64, origin: [i64; 2]) -> Result<()> {
        if self.proxies.as_ref().is_some_and(|(old, base, tag)| {
            *tag == mesh && *base == origin && Arc::ptr_eq(old, proxies)
        }) {
            return Ok(());
        }
        let mut trees: Vec<_> = proxies
            .iter()
            .flat_map(|batch| batch.in_frame(origin))
            .filter(|p| p.mesh == mesh)
            .map(|p| (p.id, p.model))
            .collect();
        trees.sort_unstable_by_key(|t| t.0);
        if self.proxies.is_some() && trees == self.trees {
            self.proxies = Some((proxies.clone(), origin, mesh));
            return Ok(());
        }
        let revision = self
            .revision
            .checked_add(1)
            .context("shadow caster revision overflow")?;
        let mut vertices = Vec::new();
        let mut bins = BTreeMap::<PageKey, Bin>::new();
        let basis = self.cfg.light_space();
        let corners = [
            Vec3::Y,
            Vec3::X,
            Vec3::Z,
            Vec3::NEG_X,
            Vec3::NEG_Z,
            Vec3::NEG_Y,
        ];
        for (i, (_, m)) in trees.iter().enumerate() {
            let to_light = basis * *m;
            let mut min = Vec2::splat(f32::INFINITY);
            let mut max = Vec2::splat(f32::NEG_INFINITY);
            for c in corners {
                let p = to_light.transform_point3(Vec3::Y * 4. + c * Vec3::new(2.1, 3.7, 2.1));
                min = min.min(p.truncate());
                max = max.max(p.truncate());
                vertices.push(p.extend(1.).to_array());
            }
            bin_footprint(self.cfg, &mut bins, min, max, i as u32);
        }
        for (key, bin) in &mut bins {
            bin.revision = self
                .bins
                .get(key)
                .filter(|old| {
                    old.members
                        .iter()
                        .map(|&i| &self.trees[i as usize])
                        .eq(bin.members.iter().map(|&i| &trees[i as usize]))
                })
                .map_or(revision, |old| old.revision);
        }
        if vertices.is_empty() {
            vertices.push([0.; 4]);
        }
        self.vertices = bytemuck::cast_slice(&vertices).into();
        self.trees = trees;
        self.bins = bins;
        self.revision = revision;
        self.proxies = Some((proxies.clone(), origin, mesh));
        Ok(())
    }

    pub fn install(
        &mut self,
        g: &mut FrameGraph,
        s: &Snapshot,
        mesh: u64,
        generation: u64,
        depths: (Resource, Option<Resource>),
        stats: Option<Resource>,
    ) -> Result<VirtualShadowMap> {
        self.refresh(&s.region_proxies, mesh, s.region_origin)?;
        Ok(install_vsm_passes(
            g,
            s,
            self.cfg,
            generation,
            CasterSource {
                bins_map: &self.bins,
                vertices_bytes: &self.vertices,
                resident_vertices: true,
                raster_shader: spv!("vsm_raster.comp"),
            },
            depths,
            stats,
        ))
    }
}

#[derive(Default)]
pub(crate) struct ShadowFrame {
    pub(crate) shadow_updates_reserved: u32,
    pub(crate) shadow_proxy_pages: usize,
}
