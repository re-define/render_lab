//! Fixed low-detail caster silhouettes shared by both representations of a streamed region.
//! Light-space bins include off-camera casters and survive a placement's coarse/fine ID change.
use super::*;
mod cache;
mod silhouettes;
use crate::{
    render::{MeshId, SceneLayers, clusters},
    scene::{Entity, Id, LightKind, Mesh, World},
};
use anyhow::ensure;
use meshoptimizer_rs::{Positions, Workspace, simplify_sloppy};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Engine-wide component key enabling sun Virtual Shadow Maps across both regional proxies and live instances.
pub const REGIONAL_VSM: &str = "engine.vsm.regional";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionalVsmSettings {
    pub finest_page_metres: f32,
    pub silhouette_triangles: usize,
}

impl RegionalVsmSettings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.finest_page_metres.is_finite()
                && self.finest_page_metres > 0.
                && (8..=4096).contains(&self.silhouette_triangles),
            "invalid regional shadow resolution"
        );
        Ok(())
    }
}

pub(crate) fn receiver_only(entity: &Entity) -> bool {
    entity
        .components
        .get(RECEIVER_ONLY)
        .and_then(|v| v.as_bool())
        == Some(true)
}

struct Shape {
    range: [u32; 2],
    bounds: (Vec3, Vec3),
    mesh: Arc<Mesh>,
    signature: u32,
}

pub struct ShadowCasters {
    cfg: VsmConfig,
    triangle_target: usize,
    generation: u64,
    views: std::sync::Mutex<std::collections::HashMap<crate::render::ViewId, ShadowView>>,
    anchor: std::sync::Mutex<super::VsmAnchor>,
    tags: BTreeMap<Id, MeshId>,
    shapes: BTreeMap<MeshId, Shape>,
    vertices: crate::rdg::rows::Rows,
}

#[repr(C)]
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy)]
struct Caster {
    to_sun: [f32; 16],
    range: [u32; 4],
}

fn mix(mut h: u32, word: u32) -> u32 {
    h ^= word;
    h = h.wrapping_mul(0x01000193);
    h ^ (h >> 16)
}

fn append_octahedron(c: Vec3, r: Vec3, out: &mut Vec<[f32; 4]>) {
    let px = (c + Vec3::X * r.x).extend(1.).to_array();
    let nx = (c - Vec3::X * r.x).extend(1.).to_array();
    let py = (c + Vec3::Y * r.y).extend(1.).to_array();
    let ny = (c - Vec3::Y * r.y).extend(1.).to_array();
    let pz = (c + Vec3::Z * r.z).extend(1.).to_array();
    let nz = (c - Vec3::Z * r.z).extend(1.).to_array();
    for tri in [
        [px, py, pz],
        [pz, py, nx],
        [nx, py, nz],
        [nz, py, px],
        [pz, ny, px],
        [nx, ny, pz],
        [nz, ny, nx],
        [px, ny, nz],
    ] {
        out.extend_from_slice(&tri);
    }
}

fn append_foliage_crown_hull(mesh: &Mesh, lo: Vec3, hi: Vec3, out: &mut Vec<[f32; 4]>) {
    const NX: usize = 6;
    const NY: usize = 5;
    const NZ: usize = 6;
    let span = (hi - lo).max(Vec3::splat(0.1));
    let cell_size = span / Vec3::new(NX as f32, NY as f32, NZ as f32);
    let mut cells = [(
        0usize,
        Vec3::splat(f32::INFINITY),
        Vec3::splat(f32::NEG_INFINITY),
    ); NX * NY * NZ];
    for &raw in &mesh.positions {
        let p = Vec3::from(raw);
        let rel = ((p - lo) / span).clamp(Vec3::ZERO, Vec3::splat(0.999_9));
        let ix = (rel.x * NX as f32) as usize;
        let iy = (rel.y * NY as f32) as usize;
        let iz = (rel.z * NZ as f32) as usize;
        let slot = &mut cells[(iy * NZ + iz) * NX + ix];
        slot.0 += 1;
        slot.1 = slot.1.min(p);
        slot.2 = slot.2.max(p);
    }
    let min_count = (mesh.positions.len() / 800).clamp(1, 10);
    let before = out.len();
    for &(count, c_lo, c_hi) in &cells {
        if count < min_count {
            continue;
        }
        let c = (c_lo + c_hi) * 0.5;
        let r = ((c_hi - c_lo) * 0.72).max(cell_size * 0.56);
        append_octahedron(c, r, out);
    }
    if out.len() == before {
        append_octahedron((lo + hi) * 0.5, (hi - lo) * 0.48, out);
    }
}

#[derive(Default)]
struct ShadowView {
    streamed: silhouettes::Streamed,
    proxies: cache::ProxyCache,
    bins: Option<PageBins>,
    last_sun_dir: Option<Vec3>,
}

struct PageBins {
    origins: [IVec2; LEVELS],
    touched: Vec<usize>,
    pages: Vec<Bin>,
    casters: Vec<Caster>,
}

impl PageBins {
    fn new(cfg: VsmConfig, center: Vec2) -> Self {
        Self {
            origins: Self::origins(cfg, center),
            touched: Vec::new(),
            pages: (0..PAGES).map(|_| Bin::default()).collect(),
            casters: Vec::new(),
        }
    }

    fn origins(cfg: VsmConfig, center: Vec2) -> [IVec2; LEVELS] {
        std::array::from_fn(|l| cfg.page_xy(center, l) - IVec2::splat(GRID as i32 / 2))
    }
    fn reset(&mut self, cfg: VsmConfig, center: Vec2) {
        self.origins = Self::origins(cfg, center);
        self.casters.clear();
        for i in self.touched.drain(..) {
            self.pages[i].members.clear();
            self.pages[i].revision = 0;
        }
    }

    fn push(&mut self, cfg: VsmConfig, caster: Caster, rect: (Vec2, Vec2), signature: u32) {
        let index = self.casters.len() as u32;
        let diameter = (rect.1 - rect.0).max_element();
        let mut used = false;
        for (level, &origin) in self.origins.iter().enumerate() {
            if level + 1 == LEVELS && diameter < 0.85 {
                continue;
            }
            let lo = (cfg.page_xy(rect.0, level) - origin).max(IVec2::ZERO);
            let hi = (cfg.page_xy(rect.1, level) - origin).min(IVec2::splat(GRID as i32 - 1));
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let page_index = level * GRID * GRID + y as usize * GRID + x as usize;
                    let bin = &mut self.pages[page_index];
                    if bin.members.is_empty() {
                        self.touched.push(page_index);
                    }
                    bin.members.push(index);
                    // Add a hash for each silhouette. Streaming can reorder identical shapes.
                    bin.revision = bin.revision.wrapping_add(signature);
                    used = true;
                }
            }
        }
        if used {
            self.casters.push(caster);
        }
    }
}

impl Shape {
    fn build(
        mesh: Arc<Mesh>,
        source: &[u32],
        triangle_target: usize,
        vertices: &mut Vec<[f32; 4]>,
        workspace: &mut Workspace,
    ) -> Result<Self> {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &index in source {
            let raw = mesh
                .positions
                .get(index as usize)
                .context("invalid shadow vertex")?;
            let p = Vec3::from(*raw);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let start_vertex: u32 = vertices.len().try_into()?;
        let kept_indices = if source.len() <= triangle_target * 3 {
            source.to_vec()
        } else {
            let pos = Positions::from_packed(&mesh.positions);
            let mut reduced =
                simplify_sloppy(source, pos, None, triangle_target * 3, 0.08, workspace)?.indices;
            if reduced.len() > triangle_target * 12 {
                let coarser = simplify_sloppy(
                    source,
                    Positions::from_packed(&mesh.positions),
                    None,
                    triangle_target * 3,
                    0.25,
                    workspace,
                )?
                .indices;
                if coarser.len() >= 24 {
                    reduced = coarser;
                }
            }
            if reduced.len() >= 24 && reduced.len() <= triangle_target * 24 {
                reduced
            } else {
                append_foliage_crown_hull(&mesh, lo, hi, vertices);
                Vec::new()
            }
        };
        for &i in &kept_indices {
            vertices.push(Vec3::from(mesh.positions[i as usize]).extend(1.).to_array());
        }
        let tri_count: u32 = ((vertices.len() as u32) - start_vertex) / 3;

        let signature = vertices[start_vertex as usize..]
            .iter()
            .flatten()
            .fold(2166136261, |h, v| mix(h, v.to_bits()));
        Ok(Self {
            range: [start_vertex, tri_count],
            bounds: (lo, hi),
            mesh,
            signature,
        })
    }
    fn project(&self, model: Mat4, world_offset: Vec3, basis: Mat4) -> cache::Projected {
        let anchored_model = Mat4::from_translation(world_offset) * model;
        let to_sun = basis * anchored_model;
        let (lo, hi) = self.bounds;
        let center = to_sun.transform_point3((lo + hi) * 0.5).truncate();
        let half = (hi - lo) * 0.5;
        let radius = (to_sun.x_axis.abs() * half.x
            + to_sun.y_axis.abs() * half.y
            + to_sun.z_axis.abs() * half.z)
            .truncate()
            .truncate();
        let sig = anchored_model
            .to_cols_array()
            .iter()
            .fold(self.signature, |h, x| mix(h, x.to_bits()));
        cache::Projected {
            caster: Caster {
                to_sun: to_sun.to_cols_array(),
                range: [self.range[0], self.range[1], 0, 0],
            },
            rect: (center - radius, center + radius),
            signature: sig,
        }
    }
}
impl ShadowCasters {
    pub fn from_world(w: &World, settings: RegionalVsmSettings) -> Result<Self> {
        settings.validate()?;
        let (&id, sun) = w
            .entities
            .iter()
            .find(|(_, e)| {
                e.light
                    .as_deref()
                    .is_some_and(|l| l.kind == LightKind::Directional)
            })
            .context("missing regional sun")?;
        let world_xf = if sun.parent.is_some() {
            w.transforms()?[&id]
        } else {
            sun.local
        };
        let sun_dir = world_xf.transform_vector3(Vec3::Z).normalize();
        let cfg = VsmConfig {
            sun_direction: sun_dir,
            base_metres: settings.finest_page_metres,
            history_seed: 0x5749_4e44_5653_4d00,
            max_updates: crate::streaming::settings::Settings::load()?.vsm_updates,
        };
        let bindings: Vec<clusters::RegionClusterBinding> = w
            .first_raw_component(clusters::REGION_BINDINGS_SETTING)
            .map(|(_, v)| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();

        let mut tags = BTreeMap::new();
        for b in &bindings {
            if b.cast_shadows
                && w.entities[&b.material]
                    .resolved_material(w)?
                    .is_none_or(|m| m.solid_caster())
            {
                tags.insert(b.tag, MeshId(b.mesh));
            }
        }
        let mut meshes = tags.values().copied().collect::<BTreeSet<_>>();
        for e in w.entities.values().filter(|e| !receiver_only(e)).chain(
            w.regions
                .iter()
                .flat_map(|i| i.templates().map(|p| &p.entity)),
        ) {
            if let Some(instance) = &e.instance {
                meshes.insert(MeshId(instance.mesh));
            }
        }
        let meshes = meshes
            .into_iter()
            .map(|id| {
                Ok((
                    id,
                    w.entities[&id.0]
                        .mesh
                        .clone()
                        .context("missing regional shadow mesh")?,
                ))
            })
            .collect::<Result<_>>()?;
        Self::new(cfg, tags, meshes, settings.silhouette_triangles)
    }

    pub fn new(
        cfg: VsmConfig,
        tags: BTreeMap<Id, MeshId>,
        meshes: BTreeMap<MeshId, Arc<Mesh>>,
        triangle_target: usize,
    ) -> Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let mut shapes = BTreeMap::new();
        let mut vertices = Vec::<[f32; 4]>::new();
        let mut workspace = Workspace::default();
        for (id, mesh) in meshes {
            if !mesh.positions.is_empty() && !mesh.indices.is_empty() {
                let shape = Shape::build(
                    mesh.clone(),
                    &mesh.indices,
                    triangle_target,
                    &mut vertices,
                    &mut workspace,
                )?;
                shapes.insert(id, shape);
            }
        }
        if vertices.is_empty() {
            vertices.push([0.; 4]);
        }
        Ok(Self {
            cfg,
            triangle_target,
            generation: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            anchor: Default::default(),
            views: Default::default(),
            tags,
            shapes,
            vertices: crate::rdg::rows::Rows::with_page_size(
                bytemuck::cast_slice::<_, u32>(&vertices),
                16384,
            ),
        })
    }

    fn project(
        &self,
        id: MeshId,
        model: Mat4,
        world_offset: Vec3,
        basis: Mat4,
    ) -> Option<cache::Projected> {
        let shape = self.shapes.get(&id)?;
        Some(shape.project(model, world_offset, basis))
    }

    pub(super) fn map(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        depth: Resource,
        stats: Resource,
    ) -> Result<VirtualShadowMap> {
        self.project_map(g, s, (depth, None), Some(stats), Casters::All)
    }

    pub(crate) fn coverage(&self) -> crate::render::geometry::CasterCoverage {
        self.cfg.caster_coverage()
    }
    pub(crate) fn project_map(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        depths: (Resource, Option<Resource>),
        stats: Option<Resource>,
        selection: Casters,
    ) -> Result<VirtualShadowMap> {
        let stage = FrameGraph::profile_start();
        let (anchor, world_offset, _) = self.anchor.lock().unwrap().resolve(s.region_origin);
        // Track the dominant non-sky directional sun per frame (matching ReSTIR DI's primary sun
        // split) rather than freezing at world load or picking a secondary zenith sky-fill light.
        let sun_luma = |l: &crate::render::RenderLight| {
            0.2126 * l.radiance[0] + 0.7152 * l.radiance[1] + 0.0722 * l.radiance[2]
        };
        let live_sun_dir = s
            .scene
            .lights
            .entries
            .iter()
            .filter(|l| l.kind == LightKind::Directional && l.sky_fraction < 0.5)
            .max_by(|a, b| sun_luma(a).total_cmp(&sun_luma(b)))
            .or_else(|| {
                s.scene
                    .lights
                    .entries
                    .iter()
                    .find(|l| l.kind == LightKind::Directional)
            })
            .map(|l| (-l.direction).normalize_or_zero())
            .filter(|dir| dir.length_squared() > 0.5);
        let effective_cfg = match live_sun_dir {
            Some(dir) if dir.distance_squared(self.cfg.sun_direction) > 1e-8 => VsmConfig {
                sun_direction: dir,
                ..self.cfg
            },
            _ => self.cfg,
        };
        let basis = effective_cfg.light_space();
        let center = basis
            .transform_point3(s.camera.eye() + world_offset)
            .truncate();
        let mut views = self.views.lock().unwrap();
        let ShadowView {
            proxies,
            bins,
            streamed,
            last_sun_dir,
        } = views.entry(s.view_id).or_default();
        if last_sun_dir
            .is_some_and(|prev| prev.distance_squared(effective_cfg.sun_direction) > 1e-8)
        {
            *proxies = cache::ProxyCache::default();
        }
        *last_sun_dir = Some(effective_cfg.sun_direction);
        streamed.update_catalog(&s.scene.meshes);
        let bins = bins.get_or_insert_with(|| PageBins::new(effective_cfg, center));
        bins.reset(effective_cfg, center);
        // A promoted live instance and its proxy must never both cast a shadow.
        g.shadows.shadow_proxy_pages =
            proxies.append(self, s, anchor, basis, bins, selection != Casters::Proxies);
        let mut skinned = super::skinned::SkinnedJobs::default();
        for inst in s.scene.instances.iter() {
            if selection == Casters::Proxies {
                break;
            }
            if inst.receiver_only || (selection == Casters::Skinned && !inst.is_skinned()) {
                continue;
            }
            let Some(mesh) = s.scene.shadow_mesh(inst) else {
                continue;
            };
            let asset = &s.scene.meshes[&mesh];
            if asset.mesh.indices.is_empty() {
                continue;
            }
            if mesh == inst.mesh && g.geometry.culled_skinned.contains(&inst.id) {
                continue;
            }
            if let Some(surface) = crate::render::geometry::shadow_surface(g, s, inst, mesh)? {
                skinned.push(inst, mesh, surface);
                continue;
            }
            let shape = match self
                .shapes
                .get(&mesh)
                .filter(|shape| Arc::ptr_eq(&shape.mesh, &asset.mesh))
            {
                Some(shape) => shape,
                None => streamed.resolve(mesh, asset, self.triangle_target, &self.vertices)?,
            };
            shape
                .project(inst.model, world_offset, basis)
                .bin(bins, effective_cfg);
        }
        let mut rows = Vec::with_capacity(PAGES);
        let mut members = Vec::with_capacity(bins.pages.iter().map(|bin| bin.members.len()).sum());
        for bin in &bins.pages {
            rows.push([
                members.len() as u32,
                bin.members.len() as u32,
                bin.revision,
                0,
            ]);
            members.extend_from_slice(&bin.members);
        }
        // Page coordinates can repeat after a distant rebase or sun rotation. Mix anchor and
        // dynamic sun orientation into the history generation so stale depths never leak.
        let sun_sig = if effective_cfg
            .sun_direction
            .distance_squared(self.cfg.sun_direction)
            > 1e-8
        {
            let [sx, sy, sz] = effective_cfg
                .sun_direction
                .to_array()
                .map(|v| (v * 4096.0).round() as i32 as u64);
            sx.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ sy.wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(19)
                ^ sz.wrapping_mul(0x94d0_49bb_1331_11eb).rotate_left(41)
        } else {
            0
        };
        let generation = self.generation
            ^ sun_sig
            ^ (anchor[0] as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (anchor[1] as u64)
                .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                .rotate_left(31);
        let core = VsmCore::prepare_anchored(g, s, effective_cfg, generation, stats, world_offset);
        if members.is_empty() {
            members.push(0);
        }
        if bins.casters.is_empty() {
            bins.casters.push(Caster {
                to_sun: [0.; 16],
                range: [0; 4],
            });
        }
        let directory = g.frame_input(
            "Regional shadow caster ranges",
            bytemuck::cast_slice(&rows).into(),
        );
        let members = g.frame_input(
            "Regional shadow membership",
            bytemuck::cast_slice(&members).into(),
        );
        let shapes = streamed.bind(g, &self.vertices);
        let instances = g.frame_input(
            "Regional shadow instance poses",
            bytemuck::cast_slice(&bins.casters).into(),
        );
        drop(views);
        core.mark_receivers(g, s, depths);
        skinned.raster(g, &core, directory);
        g.pass_in(
            PassPhase::Lighting,
            "VSM rasterize stable regional silhouettes",
            Op::ComputeIndirect {
                program: Dispatch {
                    shader: Shader::Compute(spv!("vsm_raster.comp")),
                    bindings: vec![
                        (core.frame, R),
                        (core.dirty, R),
                        (directory, R),
                        (members, R),
                        (shapes, R),
                        (core.pool, RW),
                        (instances, R),
                    ],
                    push: vec![],
                },
                args: core.args,
                offset: 12,
            },
        );
        g.profile_end("regional_shadow_map", stage);
        Ok(core.output())
    }

    pub(crate) fn build_mask(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        ids: Resource,
        depth: Resource,
    ) -> Result<Resource> {
        let stats = g.input("Regional sun shadow counters", vec![0; 116]);
        let map = self.map(g, s, depth, stats)?;
        let mask = map.resolve_mask(g, s, ids, depth, SunReceivers::Regional { counters: stats });
        g.pass(
            "Read regional sun shadow coverage",
            Op::Counters {
                buffer: stats,
                first: 21,
                labels: vec![
                    "Sun shadow pages requested",
                    "Sun shadow cache hits",
                    "Sun shadow dirty pages",
                    "Sun shadow empty pages",
                    "Sun shadow deferred pages",
                    "Sun shadowed pixels",
                    "Sun shadow uncovered interior pixels",
                    "Sun shadow parent-filter pixels",
                ],
            },
        );
        Ok(mask)
    }

    pub fn draw(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()> {
        let stats = g.input("Regional sun shadow counters", vec![0; 116]);
        let map = self.map(g, s, layers.depth, stats)?;
        map.resolve(g, s, layers, SunReceivers::Regional { counters: stats });
        g.pass(
            "Read regional sun shadow coverage",
            Op::Counters {
                buffer: stats,
                first: 21,
                labels: vec![
                    "Sun shadow pages requested",
                    "Sun shadow cache hits",
                    "Sun shadow dirty pages",
                    "Sun shadow empty pages",
                    "Sun shadow deferred pages",
                    "Sun shadowed pixels",
                    "Sun shadow uncovered interior pixels",
                    "Sun shadow parent-filter pixels",
                ],
            },
        );
        Ok(())
    }
}
