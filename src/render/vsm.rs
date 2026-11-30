//! General-purpose receiver-driven Virtual Shadow Map (VSM) clipmaps for proxy and triangle casters.
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, Id, Mat4, MeshId, RenderInstance, Snapshot, spirv as spv, vertex_matrix},
    scene::regions::ProxySet,
};
use Access::{
    ComputeRead as R, ComputeReadWrite as RW, ComputeSample as SAMPLE, ComputeWrite as W,
};
use anyhow::{Context, Result};
use glam::{IVec2, Vec2, Vec3};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

pub const LEVELS: usize = 5;
pub const GRID: usize = 8;
pub const TILE: usize = 64;
pub const SLOTS: usize = 128;
pub const UPDATES: usize = 80;
pub const PAGES: usize = LEVELS * GRID * GRID;

pub type PageKey = (usize, i32, i32);

#[derive(Clone, Copy, Debug)]
pub struct VsmConfig {
    pub sun_direction: Vec3,
    pub base_metres: f32,
    pub history_seed: u64,
}

impl Default for VsmConfig {
    fn default() -> Self {
        Self {
            sun_direction: Vec3::new(-0.35, 0.82, 0.51).normalize(),
            base_metres: 2.0,
            history_seed: 0x5653_4d00_0000_0000,
        }
    }
}

impl VsmConfig {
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

#[derive(Default)]
pub(crate) struct Bin {
    pub members: Vec<u32>,
    pub revision: u32,
}

fn dispatch_vsm_compute(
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

struct CasterSource<'a> {
    bins_map: &'a BTreeMap<PageKey, Bin>,
    vertices_bytes: &'a Arc<[u8]>,
    resident_vertices: bool,
    raster_shader: &'static [u8],
}

fn install_vsm_passes(
    g: &mut FrameGraph,
    s: &Snapshot,
    cfg: VsmConfig,
    generation: u64,
    source: CasterSource<'_>,
    (depth, actor): (Resource, Option<Resource>),
    stats: Option<Resource>,
) -> VirtualShadowMap {
    let basis = cfg.light_space();
    let center = basis.transform_point3(s.camera.eye()).truncate();
    let mut frame = bytemuck::bytes_of(&basis.to_cols_array()).to_vec();
    frame.extend(bytemuck::bytes_of(
        &s.view_projection().inverse().to_cols_array(),
    ));
    let mut bins = Vec::with_capacity(PAGES);
    let mut indices = Vec::<u32>::new();
    for level in 0..LEVELS {
        let origin = cfg.page_xy(center, level) - IVec2::splat(GRID as i32 / 2);
        frame.extend(bytemuck::bytes_of(&[
            origin.x,
            origin.y,
            cfg.page_width(level).to_bits() as i32,
            0,
        ]));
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
    }
    if indices.is_empty() {
        indices.push(0);
    }
    frame.extend(bytemuck::bytes_of(&[
        GRID as u32,
        TILE as u32,
        SLOTS as u32,
        UPDATES as u32,
    ]));
    let frame = g.input("Directional shadow clipmaps", frame);
    let bins = g.input(
        "Virtual shadow caster ranges",
        bytemuck::cast_slice(&bins).to_vec(),
    );
    let members = g.input(
        "Virtual shadow caster indices",
        bytemuck::cast_slice(&indices).to_vec(),
    );
    let vertices = if source.resident_vertices {
        let r = g.resident_input(
            "Directional shadow caster vertices",
            source.vertices_bytes.clone(),
        );
        g.stream_roots.insert(r);
        r
    } else {
        g.frame_input(
            "Directional shadow caster vertices",
            source.vertices_bytes.clone(),
        )
    };
    let requests = g.input(
        "Visible virtual shadow pages",
        vec![0; PAGES.div_ceil(32) * 4],
    );
    let table = g.local_buffer("Virtual shadow page table", PAGES * 4);
    let dirty = g.local_buffer("Dirty virtual shadow pages", SLOTS * 8);
    let args = g.input("Shadow page indirect commands", vec![0; 24]);
    let stats = stats.unwrap_or_else(|| g.input("VSM internal counters", vec![0; 116]));
    let key = cfg.history_seed ^ generation.rotate_left(1);
    let tags = g.geometry_history("Physical shadow page identities", key, SLOTS * 16);
    let pool = g.geometry_history("Physical shadow depths", key ^ 1, SLOTS * TILE * TILE * 4);
    g.prefer_local_buffer(pool);
    let mut inputs = vec![(frame, R), (requests, RW), (depth, SAMPLE)];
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
    dispatch_vsm_compute(
        g,
        "VSM allocate physical pages",
        spv!("vsm_allocate.comp"),
        &[
            (frame, R),
            (requests, R),
            (bins, R),
            (tags, RW),
            (table, W),
            (dirty, W),
            (args, W),
            (stats, RW),
        ],
        [1, 1, 1],
    );
    for (name, shader, offset, bindings) in [
        (
            "VSM clear dirty pages",
            spv!("vsm_clear.comp").as_slice(),
            0,
            vec![(frame, R), (dirty, R), (pool, RW)],
        ),
        (
            "VSM rasterize dirty pages",
            source.raster_shader,
            12,
            vec![
                (frame, R),
                (dirty, R),
                (bins, R),
                (members, R),
                (vertices, R),
                (pool, RW),
            ],
        ),
    ] {
        g.pass(
            name,
            Op::ComputeIndirect {
                program: Dispatch {
                    shader: Shader::Compute(shader),
                    bindings,
                    push: vec![],
                },
                args,
                offset,
            },
        );
    }
    VirtualShadowMap { frame, table, pool }
}

/// Octahedron proxy casters for streamed vegetation canopies.
pub struct ProxyCasters {
    cfg: VsmConfig,
    proxies: Option<ProxySet>,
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
    pub fn refresh(&mut self, proxies: &ProxySet, mesh: u64) -> Result<()> {
        if self
            .proxies
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, proxies))
        {
            return Ok(());
        }
        let mut trees: Vec<_> = proxies
            .iter()
            .flat_map(|batch| batch.iter())
            .filter(|p| p.mesh == mesh)
            .map(|p| (p.id, p.model))
            .collect();
        trees.sort_unstable_by_key(|t| t.0);
        if self.proxies.is_some() && trees == self.trees {
            self.proxies = Some(proxies.clone());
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
            for level in 0..LEVELS {
                let lo = self.cfg.page_xy(min, level);
                let hi = self.cfg.page_xy(max, level);
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        bins.entry((level, x, y))
                            .or_default()
                            .members
                            .push(i as u32);
                    }
                }
            }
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
        self.proxies = Some(proxies.clone());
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
        self.refresh(&s.region_proxies, mesh)?;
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

#[derive(Clone, PartialEq)]
struct BatchSignature {
    owner: Id,
    pose_tag: (u64, usize),
    batch_index: u32,
}

struct CachedPose {
    pose_tag: (u64, usize),
    center_xy: Vec2,
    radius_xy: f32,
    /// Packed 8-triangle batches in light space (`24 * [f32; 4]` per batch) plus `(min_xy, max_xy)`.
    batches: Vec<([[f32; 4]; 24], Vec2, Vec2)>,
}

/// General-purpose triangle VSM caster cache supporting both rigid and skinned dynamic actors.
/// Triangles are grouped into 8-triangle SIMD batches matching `vsm_raster_triangles.comp`.
pub struct TriangleCasters {
    cfg: VsmConfig,
    cached_poses: HashMap<(Id, MeshId), CachedPose>,
    signatures: Vec<BatchSignature>,
    vertices: Arc<[u8]>,
    bins: BTreeMap<PageKey, Bin>,
    revision: u32,
}

impl TriangleCasters {
    pub fn new(cfg: VsmConfig) -> Self {
        Self {
            cfg,
            cached_poses: HashMap::new(),
            signatures: Vec::new(),
            vertices: bytemuck::cast_slice(&[[0.0f32; 4]; 24]).into(),
            bins: BTreeMap::new(),
            revision: 1,
        }
    }

    pub fn refresh_instances(
        &mut self,
        s: &Snapshot,
        include: impl Fn(&RenderInstance) -> bool,
    ) -> Result<()> {
        let basis = self.cfg.light_space();
        let cam_xy = basis.transform_point3(s.camera.eye()).truncate();
        let max_half_span = self.cfg.page_width(LEVELS - 1) * (GRID as f32 * 0.5 + 1.5);

        let mut active_keys = Vec::new();
        for instance in s.scene.instances.iter() {
            if !include(instance) {
                continue;
            }
            let palette_ptr = instance
                .palette
                .as_ref()
                .map_or(0usize, |p| Arc::as_ptr(p) as *const () as usize);
            let pose_tag = (instance.transform_version, palette_ptr);
            let cache_key = (instance.id, instance.mesh);
            let needs_pose = self
                .cached_poses
                .get(&cache_key)
                .is_none_or(|c| c.pose_tag != pose_tag);
            if needs_pose {
                let asset = &s.scene.meshes[&instance.mesh];
                let mesh = &asset.mesh;
                let world_palette: Option<Vec<Mat4>> = instance.palette.as_ref().map(|pal| {
                    let root = instance.model * instance.palette_root;
                    pal.iter().map(|&m| root * m).collect()
                });
                let mut light_positions = Vec::with_capacity(mesh.positions.len());
                let mut lo_xy = Vec2::splat(f32::INFINITY);
                let mut hi_xy = Vec2::splat(f32::NEG_INFINITY);
                for (k, &pos) in mesh.positions.iter().enumerate() {
                    let world_m = vertex_matrix(mesh, k, instance.model, world_palette.as_deref())?;
                    let lp =
                        basis.transform_point3(world_m.transform_point3(Vec3::from_array(pos)));
                    lo_xy = lo_xy.min(lp.truncate());
                    hi_xy = hi_xy.max(lp.truncate());
                    light_positions.push(lp);
                }
                let center_xy = (lo_xy + hi_xy) * 0.5;
                let radius_xy = ((hi_xy - lo_xy) * 0.5).max_element().max(0.0);
                let mut batches = Vec::with_capacity((mesh.indices.len() / 3).div_ceil(8));
                for chunk in mesh.indices.chunks(24) {
                    let mut verts = [[0.0f32; 4]; 24];
                    let mut b_min = Vec2::splat(f32::INFINITY);
                    let mut b_max = Vec2::splat(f32::NEG_INFINITY);
                    for (t, tri) in chunk.chunks_exact(3).enumerate() {
                        for c in 0..3 {
                            let p = light_positions[tri[c] as usize];
                            b_min = b_min.min(p.truncate());
                            b_max = b_max.max(p.truncate());
                            verts[t * 3 + c] = [p.x, p.y, p.z, 1.0];
                        }
                    }
                    if b_min.x <= b_max.x {
                        batches.push((verts, b_min, b_max));
                    }
                }
                self.cached_poses.insert(
                    cache_key,
                    CachedPose {
                        pose_tag,
                        center_xy,
                        radius_xy,
                        batches,
                    },
                );
            }
            let cached = &self.cached_poses[&cache_key];
            if (cached.center_xy - cam_xy).abs().max_element() - cached.radius_xy <= max_half_span {
                active_keys.push(cache_key);
            }
        }
        self.cached_poses
            .retain(|&(id, _), _| s.scene.instances.iter().any(|inst| inst.id == id));
        active_keys.sort_unstable();

        let mut next_signatures = Vec::new();
        let mut vertices = Vec::<[f32; 4]>::new();
        let mut next_bins = BTreeMap::<PageKey, Bin>::new();

        for key in active_keys {
            let cached = &self.cached_poses[&key];
            for (b_idx, &(ref verts, b_min, b_max)) in cached.batches.iter().enumerate() {
                let global_batch = next_signatures.len() as u32;
                next_signatures.push(BatchSignature {
                    owner: key.0,
                    pose_tag: cached.pose_tag,
                    batch_index: b_idx as u32,
                });
                vertices.extend_from_slice(verts);
                for level in 0..LEVELS {
                    let lo = self.cfg.page_xy(b_min, level);
                    let hi = self.cfg.page_xy(b_max, level);
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            next_bins
                                .entry((level, x, y))
                                .or_default()
                                .members
                                .push(global_batch);
                        }
                    }
                }
            }
        }
        if next_signatures == self.signatures {
            return Ok(());
        }
        let revision = self
            .revision
            .checked_add(1)
            .context("triangle shadow caster revision overflow")?;
        for (page_key, bin) in &mut next_bins {
            bin.revision = self
                .bins
                .get(page_key)
                .filter(|old| {
                    old.members.len() == bin.members.len()
                        && old
                            .members
                            .iter()
                            .map(|&i| &self.signatures[i as usize])
                            .eq(bin.members.iter().map(|&i| &next_signatures[i as usize]))
                })
                .map_or(revision, |old| old.revision);
        }
        if vertices.is_empty() {
            vertices.extend_from_slice(&[[0.0f32; 4]; 24]);
        }
        self.vertices = bytemuck::cast_slice(&vertices).into();
        self.signatures = next_signatures;
        self.bins = next_bins;
        self.revision = revision;
        Ok(())
    }

    pub fn install(
        &mut self,
        g: &mut FrameGraph,
        s: &Snapshot,
        generation: u64,
        include: impl Fn(&RenderInstance) -> bool,
        depths: (Resource, Option<Resource>),
        stats: Option<Resource>,
    ) -> Result<VirtualShadowMap> {
        self.refresh_instances(s, include)?;
        Ok(install_vsm_passes(
            g,
            s,
            self.cfg,
            generation,
            CasterSource {
                bins_map: &self.bins,
                vertices_bytes: &self.vertices,
                resident_vertices: false,
                raster_shader: spv!("vsm_raster_triangles.comp"),
            },
            depths,
            stats,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        rdg::Storage,
        render::Camera,
        scene::{Entity, Instance, World, regions::Proxy},
    };

    fn compute(
        g: &mut FrameGraph,
        name: &str,
        shader: &'static [u8],
        bindings: &[(Resource, Access)],
        push: &[u8],
        groups: [u32; 3],
    ) {
        g.pass(
            name,
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(shader),
                    bindings: bindings.to_vec(),
                    push: push.to_vec(),
                },
                groups,
            },
        );
    }

    fn trees(list: &[(u64, Vec3)]) -> ProxySet {
        Arc::new(vec![
            list.iter()
                .map(|&(id, pos)| Proxy {
                    id,
                    mesh: 1,
                    model: Mat4::from_translation(pos),
                })
                .collect(),
        ])
    }

    #[test]
    fn absolute_page_versions_follow_caster_footprints() -> Result<()> {
        let mut c = ProxyCasters::default();
        let cfg = c.cfg;
        let far = Vec3::X * 40.;
        c.refresh(&trees(&[(1, Vec3::ZERO), (2, far)]), 1)?;
        let initial = c.revision;
        c.refresh(&trees(&[(2, far), (1, Vec3::ZERO)]), 1)?;
        assert_eq!(c.revision, initial);
        let key = |w| {
            let xy = cfg.page_xy(
                cfg.light_space()
                    .transform_point3(w + 4. * Vec3::Y)
                    .truncate(),
                0,
            );
            (0, xy.x, xy.y)
        };
        c.refresh(&trees(&[(1, Vec3::X * 0.1), (2, far)]), 1)?;
        assert_ne!(c.bins[&key(Vec3::ZERO)].revision, initial);
        assert_eq!(c.bins[&key(far)].revision, initial);
        c.refresh(&trees(&[(2, far)]), 1)?;
        assert!(!c.bins.contains_key(&key(Vec3::ZERO)));
        assert_eq!(c.bins[&key(far)].revision, initial);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn shadow_allocator_preserves_coarse_coverage_under_pressure() -> Result<()> {
        let mut gpu = crate::rhi::Backend::open()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        for (hits, updates) in [(0, 80), (80, 48), (128, 0)] {
            let mut g = FrameGraph::new([PAGES as u32, 1]);
            let mut config = vec![0u32; 32 + LEVELS * 4];
            config.extend([GRID as u32, TILE as u32, SLOTS as u32, UPDATES as u32]);
            let frame = g.input("clipmaps", bytemuck::cast_slice(&config).to_vec());
            let requests = g.input("requested", vec![255; PAGES / 8]);
            let bins = g.input(
                "casters",
                bytemuck::cast_slice(&vec![[0u32, 1, 1, 0]; PAGES]).to_vec(),
            );
            let tags = g.geometry_history("cached keys", 0x71, SLOTS * 16);
            let table = g.input("page table", vec![0; PAGES * 4]);
            let dirty = g.local_buffer("dirty", SLOTS * 8);
            let args = g.input("dispatch", vec![0; 24]);
            let stats = g.input("stats", vec![0; 116]);
            compute(
                &mut g,
                "allocate",
                spv!("vsm_allocate.comp"),
                &[
                    (frame, R),
                    (requests, R),
                    (bins, R),
                    (tags, RW),
                    (table, W),
                    (dirty, W),
                    (args, W),
                    (stats, RW),
                ],
                &[],
                [1, 1, 1],
            );
            g.pass(
                "counters",
                Op::Counters {
                    buffer: stats,
                    first: 21,
                    labels: vec!["requests", "hits", "updates", "empty", "deferred"],
                },
            );
            g.set_output(table);
            let f = gpu.execute(g.compile()?, &workers)?;
            assert_eq!(f.counters["hits"], hits);
            assert_eq!(f.counters["updates"], updates);
            assert_eq!(f.counters["deferred"], PAGES as u64 - hits - updates);
            let slots: Vec<_> = f
                .pixels
                .chunks_exact(4)
                .map(|v| u32::from_ne_bytes(v.try_into().unwrap()))
                .collect();
            assert!(
                slots[(LEVELS - 1) * GRID * GRID..]
                    .iter()
                    .all(|&s| s > 0 && s <= SLOTS as u32)
            );
            let assigned: std::collections::BTreeSet<_> =
                slots.into_iter().filter(|&s| s != 0).collect();
            assert_eq!(assigned.len() as u64, hits + updates);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn virtual_shadow_pages_survive_camera_motion_and_invalidate_changed_casters() -> Result<()> {
        let mut cache = ProxyCasters::default();
        let gpu = &mut crate::rhi::Backend::open()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let sun = Vec3::new(-0.35, 0.82, 0.51);
        let point = Vec3::Y * 4. - sun * (4. / sun.y);
        let mut camera = Camera {
            near_floor: 0.,
            target: point,
            distance: 7.,
            pitch: 0.8,
            yaw: 0.,
        };
        let mut render = |camera: Camera, trees: ProxySet| -> Result<(u32, u64, u64)> {
            let extent = [33u32, 33];
            let mut snap = Snapshot::new(
                &World::default(),
                camera,
                extent,
                Arc::new(crate::render::MaterialPrograms::default()),
            )?;
            snap.region_proxies = trees;
            let mut g = FrameGraph::new(extent);
            g.display_extent = Some([1, 1]);
            let far = g.input(
                "Sky depth",
                bytemuck::cast_slice(&vec![0f32; 33 * 33]).to_vec(),
            );
            let depth = g.resource("Test scene depth", Storage::Depth);
            g.pass(
                "Clear depth",
                Op::WritePixels {
                    buffer: far,
                    image: depth,
                },
            );
            let stats = g.input("Shadow counters", vec![0; 116]);
            let map = cache.install(&mut g, &snap, 1, 7, (depth, None), Some(stats))?;
            let pts = g.input(
                "Receiver",
                bytemuck::bytes_of(&point.extend(1.).to_array()).to_vec(),
            );
            let result = g.input("Visibility at receiver", vec![0; 4]);
            compute(
                &mut g,
                "Read virtual shadow at receiver",
                spv!("vsm_probe.comp"),
                &[
                    (map.frame, R),
                    (map.table, R),
                    (map.pool, R),
                    (pts, R),
                    (result, W),
                ],
                &[],
                [1, 1, 1],
            );
            g.pass(
                "Read VSM counters",
                Op::Counters {
                    buffer: stats,
                    first: 22,
                    labels: vec!["hits", "updates"],
                },
            );
            g.set_output(result);
            let frame = gpu.execute(g.compile()?, &workers)?;
            Ok((
                u32::from_ne_bytes(frame.pixels.try_into().unwrap()),
                frame.counters["hits"],
                frame.counters["updates"],
            ))
        };
        let occluder = trees(&[(1, Vec3::ZERO)]);
        let (shade, _, dirty) = render(camera, occluder.clone())?;
        assert_eq!(shade & 511, 256 + 57);
        assert!(dirty > 0);
        let (_, hits, dirty) = render(camera, occluder.clone())?;
        assert!(hits > 0);
        assert_eq!(dirty, 0);
        camera.target.x += 1.;
        let (shade, hits, _) = render(camera, occluder)?;
        assert_eq!(shade & 511, 256 + 57);
        assert!(hits > 0);
        let (lit, _, _) = render(camera, trees(&[(1, Vec3::X * 15.)]))?;
        assert_eq!(lit & 511, 256 + 100);
        let (shade, _, dirty) = render(camera, trees(&[(1, Vec3::ZERO)]))?;
        assert_eq!(shade & 511, 256 + 57);
        assert!(dirty > 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan descriptor heaps"]
    fn triangle_vsm_casters_occlude_receivers_and_cache_unchanged_poses() -> Result<()> {
        let cfg = VsmConfig::default();
        let mut casters = TriangleCasters::new(cfg);
        let gpu = &mut crate::rhi::Backend::open()?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let sun = cfg.sun_direction;
        let blocker_pos = Vec3::new(0.0, 2.0, 0.0);
        let receiver = blocker_pos - sun * (2.0 / sun.y);
        let camera = Camera {
            near_floor: 0.,
            target: receiver,
            distance: 7.,
            pitch: 0.8,
            yaw: 0.,
        };
        let mut world = World::default();
        let cube = world.spawn(Entity {
            mesh: Some(Arc::new(crate::assets::primitives::cube())),
            ..Default::default()
        });
        let actor = world.spawn(Entity {
            local: Mat4::from_translation(blocker_pos),
            instance: Some(Instance::new(cube, None)),
            ..Default::default()
        });
        world.validate()?;
        let mut extractor = crate::render::SceneExtractor::default();
        let programs = Arc::new(crate::render::MaterialPrograms::default());

        let mut probe = |world: &World| -> Result<(u32, u64, u64)> {
            let extent = [33u32, 33];
            let snap = extractor.snapshot(world, camera, extent, programs.clone())?;
            let mut g = FrameGraph::new(extent);
            g.display_extent = Some([1, 1]);
            let far = g.input(
                "Sky depth",
                bytemuck::cast_slice(&vec![0f32; 33 * 33]).to_vec(),
            );
            let depth = g.resource("Test scene depth", Storage::Depth);
            g.pass(
                "Clear depth",
                Op::WritePixels {
                    buffer: far,
                    image: depth,
                },
            );
            let stats = g.input("Shadow counters", vec![0; 116]);
            let map = casters.install(&mut g, &snap, 99, |_| true, (depth, None), Some(stats))?;
            let pts = g.input(
                "Receiver",
                bytemuck::bytes_of(&receiver.extend(1.).to_array()).to_vec(),
            );
            let result = g.input("Visibility at receiver", vec![0; 4]);
            compute(
                &mut g,
                "Read virtual shadow at receiver",
                spv!("vsm_probe.comp"),
                &[
                    (map.frame, R),
                    (map.table, R),
                    (map.pool, R),
                    (pts, R),
                    (result, W),
                ],
                &[],
                [1, 1, 1],
            );
            g.pass(
                "Read VSM counters",
                Op::Counters {
                    buffer: stats,
                    first: 22,
                    labels: vec!["hits", "updates"],
                },
            );
            g.set_output(result);
            let f = gpu.execute(g.compile()?, &workers)?;
            let v = u32::from_ne_bytes(f.pixels.try_into().unwrap());
            Ok((v, f.counters["hits"], f.counters["updates"]))
        };

        let (shadowed, hits, updates) = probe(&world)?;
        assert_eq!(shadowed & 511, 256 + 57);
        assert!(hits == 0 && updates > 0);
        let (cached_val, hits, updates) = probe(&world)?;
        assert_eq!(cached_val & 511, 256 + 57);
        assert!(hits > 0 && updates == 0);
        world.entities.get_mut(&actor).unwrap().local = Mat4::from_translation(Vec3::X * 30.0);
        let (lit, _, _) = probe(&world)?;
        assert_eq!(lit & 511, 256 + 100);
        Ok(())
    }
}
