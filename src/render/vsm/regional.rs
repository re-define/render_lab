//! Fixed low-detail caster silhouettes shared by both representations of a streamed region.
//! Light-space bins include off-camera casters and survive a placement's coarse/fine ID change.
use super::*;
use crate::{
    render::{MeshId, SceneLayers, clusters, post::ColorEncoding, vertex_matrix},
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

fn receiver_only(entity: &Entity) -> bool {
    entity
        .components
        .get(RECEIVER_ONLY)
        .and_then(|v| v.as_bool())
        == Some(true)
}

struct Shape {
    range: [u32; 2],
    bounds: (Vec3, Vec3),
    indices: Vec<u32>,
    mesh: Arc<Mesh>,
}

pub(crate) struct RegionalCasters {
    cfg: VsmConfig,
    generation: u64,
    anchor: std::sync::Mutex<Option<[i64; 2]>>,
    tags: BTreeMap<Id, MeshId>,
    excluded_instances: BTreeSet<Id>,
    shapes: BTreeMap<MeshId, Shape>,
    vertices: Arc<[u8]>,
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

struct PageBins {
    origins: [IVec2; LEVELS],
    pages: Vec<Bin>,
    casters: Vec<Caster>,
}

impl PageBins {
    fn new(cfg: VsmConfig, center: Vec2) -> Self {
        Self {
            origins: std::array::from_fn(|l| {
                cfg.page_xy(center, l) - IVec2::splat(GRID as i32 / 2)
            }),
            pages: (0..PAGES).map(|_| Bin::default()).collect(),
            casters: Vec::new(),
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
                    let bin = &mut self.pages[level * GRID * GRID + y as usize * GRID + x as usize];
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

impl RegionalCasters {
    pub fn from_world(w: &World, settings: RegionalVsmSettings) -> Result<Self> {
        settings.validate()?;
        let (&id, sun) = w
            .entities
            .iter()
            .find(|(_, e)| e.light.is_some_and(|l| l.kind == LightKind::Directional))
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

        let tags = bindings
            .iter()
            .filter(|b| {
                b.cast_shadows
                    && w.entities[&b.material]
                        .material
                        .as_ref()
                        .is_none_or(|m| m.solid_caster())
            })
            .map(|b| (b.tag, MeshId(b.mesh)))
            .collect::<BTreeMap<_, _>>();
        let mut meshes = tags.values().copied().collect::<BTreeSet<_>>();
        for e in w.entities.values().filter(|e| !receiver_only(e)).chain(
            w.regions
                .iter()
                .flat_map(|i| i.prototypes.iter().map(|p| &p.entity)),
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
        // Receiver-only backdrops (horizon hills/water/quay/forest belts) own their own
        // distant coverage and may share primitive meshes (such as cubes) with active props.
        let backdrop = w
            .entities
            .iter()
            .filter_map(|(&id, e)| (e.instance.is_some() && receiver_only(e)).then_some(id))
            .collect();
        Self::new(cfg, tags, backdrop, meshes, settings.silhouette_triangles)
    }

    pub fn new(
        cfg: VsmConfig,
        tags: BTreeMap<Id, MeshId>,
        excluded_instances: BTreeSet<Id>,
        meshes: BTreeMap<MeshId, Arc<Mesh>>,
        triangle_target: usize,
    ) -> Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let mut shapes = BTreeMap::new();
        let mut vertices = Vec::<[f32; 4]>::new();
        let mut workspace = Workspace::default();
        for (id, mesh) in meshes {
            if mesh.positions.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for &raw in &mesh.positions {
                let p = Vec3::from(raw);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let start_vertex: u32 = vertices.len().try_into()?;
            let mut kept_indices = Vec::new();
            if mesh.indices.len() <= triangle_target * 3 {
                kept_indices = mesh.indices.clone();
                for &i in &kept_indices {
                    vertices.push(Vec3::from(mesh.positions[i as usize]).extend(1.).to_array());
                }
            } else {
                let pos = Positions::from_packed(&mesh.positions);
                let mut reduced = simplify_sloppy(
                    &mesh.indices,
                    pos,
                    None,
                    triangle_target * 3,
                    0.08,
                    &mut workspace,
                )?
                .indices;
                if reduced.len() > triangle_target * 12 {
                    let coarser = simplify_sloppy(
                        &mesh.indices,
                        Positions::from_packed(&mesh.positions),
                        None,
                        triangle_target * 3,
                        0.25,
                        &mut workspace,
                    )?
                    .indices;
                    if coarser.len() >= 24 {
                        reduced = coarser;
                    }
                }
                if reduced.len() >= 24 && reduced.len() <= triangle_target * 24 {
                    for &i in &reduced {
                        vertices.push(Vec3::from(mesh.positions[i as usize]).extend(1.).to_array());
                    }
                    kept_indices = reduced;
                } else {
                    // Disconnected botanical leaf cards collapse under edge/grid simplification;
                    // build a tight 6x5x6 volumetric octahedral hull over occupied canopy boughs.
                    append_foliage_crown_hull(&mesh, lo, hi, &mut vertices);
                }
            }
            let tri_count: u32 = ((vertices.len() as u32) - start_vertex) / 3;
            if tri_count == 0 {
                continue;
            }
            shapes.insert(
                id,
                Shape {
                    range: [start_vertex, tri_count],
                    bounds: (lo, hi),
                    indices: kept_indices,
                    mesh,
                },
            );
        }
        if vertices.is_empty() {
            vertices.push([0.; 4]);
        }
        Ok(Self {
            cfg,
            generation: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            anchor: Default::default(),
            tags,
            excluded_instances,
            shapes,
            vertices: bytemuck::cast_slice(&vertices).into(),
        })
    }

    fn rigid(&self, bins: &mut PageBins, id: MeshId, model: Mat4, world_offset: Vec3, basis: Mat4) {
        let Some(shape) = self.shapes.get(&id) else {
            return;
        };
        let anchored_model = Mat4::from_translation(world_offset) * model;
        let to_sun = basis * anchored_model;
        let (lo, hi) = shape.bounds;
        let center = to_sun.transform_point3((lo + hi) * 0.5).truncate();
        let half = (hi - lo) * 0.5;
        let radius = (to_sun.x_axis.abs() * half.x
            + to_sun.y_axis.abs() * half.y
            + to_sun.z_axis.abs() * half.z)
            .truncate()
            .truncate();
        let outer = LEVELS - 1;
        let origin = bins.origins[outer].as_vec2() * self.cfg.page_width(outer);
        if (center + radius).cmplt(origin).any()
            || (center - radius)
                .cmpgt(origin + Vec2::splat(GRID as f32 * self.cfg.page_width(outer)))
                .any()
        {
            return;
        }
        let sig = anchored_model
            .to_cols_array()
            .iter()
            .fold(mix(2166136261, id.0 as u32), |h, x| mix(h, x.to_bits()));
        bins.push(
            self.cfg,
            Caster {
                to_sun: to_sun.to_cols_array(),
                range: [shape.range[0], shape.range[1], 0, 0],
            },
            (center - radius, center + radius),
            sig,
        );
    }

    pub(super) fn map(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        depth: Resource,
        stats: Resource,
    ) -> Result<VirtualShadowMap> {
        let anchor = {
            let mut slot = self.anchor.lock().unwrap();
            match *slot {
                Some(a)
                    if (s.region_origin[0] - a[0]).abs() <= 512
                        && (s.region_origin[1] - a[1]).abs() <= 512 =>
                {
                    a
                }
                _ => *slot.insert(s.region_origin),
            }
        };
        let world_offset = crate::scene::regions::cell_offset(s.region_origin, anchor);
        let basis = self.cfg.light_space();
        let mut bins = PageBins::new(
            self.cfg,
            basis
                .transform_point3(s.camera.eye() + world_offset)
                .truncate(),
        );
        // A region may use a transition proxy or a promoted instance. Each logical placement
        // contributes once even during handoff. Immutable templates are independent of fine pages.
        let instances = &s.scene.instances;
        for proxy in s.region_proxies.iter().flat_map(|p| p.iter()) {
            if let Some(&id) = self.tags.get(&proxy.mesh)
                && instances.binary_search_by_key(&proxy.id, |i| i.id).is_err()
            {
                self.rigid(&mut bins, id, proxy.model, world_offset, basis);
            }
        }
        let mut posed = Vec::<[f32; 4]>::new();
        for inst in s.scene.instances.iter() {
            if self.excluded_instances.contains(&inst.id) {
                continue;
            }
            if inst
                .material
                .is_some_and(|id| !s.scene.materials[&id].solid_caster())
            {
                continue;
            }
            let Some(shape) = self.shapes.get(&inst.mesh) else {
                continue;
            };
            let Some(palette) = inst.palette.as_ref() else {
                self.rigid(&mut bins, inst.mesh, inst.model, world_offset, basis);
                continue;
            };
            let anchored_root = Mat4::from_translation(world_offset) * inst.palette_root;
            let anchored_model = Mat4::from_translation(world_offset) * inst.model;
            let palette = palette
                .iter()
                .map(|m| anchored_root * *m)
                .collect::<Vec<_>>();
            let start = posed.len();
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = Vec2::splat(f32::NEG_INFINITY);
            let mut sig = 2166136261;
            for &v in &shape.indices {
                let i = v as usize;
                let m = vertex_matrix(&shape.mesh, i, anchored_model, Some(&palette))?;
                let p = (basis * m).transform_point3(shape.mesh.positions[i].into());
                for x in p.to_array() {
                    sig = mix(sig, x.to_bits());
                }
                lo = lo.min(p.truncate());
                hi = hi.max(p.truncate());
                posed.push(p.extend(1.).to_array());
            }
            bins.push(
                self.cfg,
                Caster {
                    to_sun: Mat4::IDENTITY.to_cols_array(),
                    range: [start.try_into()?, shape.range[1], 1, 0],
                },
                (lo, hi),
                sig,
            );
        }
        let mut rows = Vec::with_capacity(PAGES);
        let mut members = Vec::new();
        for bin in bins.pages {
            rows.push([
                members.len() as u32,
                bin.members.len() as u32,
                bin.revision,
                0,
            ]);
            members.extend(bin.members);
        }
        let core = VsmCore::prepare_anchored(
            g,
            s,
            self.cfg,
            self.generation,
            Some(stats),
            world_offset,
            |_, _| {},
        );
        if members.is_empty() {
            members.push(0);
        }
        if posed.is_empty() {
            posed.push([0.; 4]);
        }
        if bins.casters.is_empty() {
            bins.casters.push(Caster {
                to_sun: [0.; 16],
                range: [0; 4],
            });
        }
        let directory = g.input(
            "Regional shadow caster ranges",
            bytemuck::cast_slice(&rows).to_vec(),
        );
        let members = g.input(
            "Regional shadow membership",
            bytemuck::cast_slice(&members).to_vec(),
        );
        let shapes = g.resident_input("Regional shadow silhouette library", self.vertices.clone());
        let instances = g.input(
            "Regional shadow instance poses",
            bytemuck::cast_slice(&bins.casters).to_vec(),
        );
        let posed = g.input(
            "Regional shadow posed silhouettes",
            bytemuck::cast_slice(&posed).to_vec(),
        );
        core.mark_receivers(g, s, (depth, None));
        core.allocate_and_clear(g, directory);
        g.pass_in(
            PassPhase::Lighting,
            "VSM rasterize stable regional silhouettes",
            Op::ComputeIndirect {
                program: Dispatch {
                    shader: Shader::Compute(spv!("vsm_raster_region.comp")),
                    bindings: vec![
                        (core.frame, R),
                        (core.dirty, R),
                        (directory, R),
                        (members, R),
                        (shapes, R),
                        (core.pool, RW),
                        (instances, R),
                        (posed, R),
                    ],
                    push: vec![],
                },
                args: core.args,
                offset: 12,
            },
        );
        Ok(core.output())
    }

    pub fn draw(&self, g: &mut FrameGraph, s: &Snapshot, layers: SceneLayers) -> Result<()> {
        let stats = g.input("Regional sun shadow counters", vec![0; 116]);
        let map = self.map(g, s, layers.depth, stats)?;
        let shader: &'static [u8] = if layers.color.encoding == ColorEncoding::LinearRgba32 {
            spv!("regional_vsm_resolve_hdr.comp")
        } else {
            spv!("regional_vsm_resolve.comp")
        };
        dispatch_vsm_compute(
            g,
            "Resolve streamed sun shadows",
            shader,
            &[
                (layers.ids, SAMPLE),
                (layers.depth, SAMPLE),
                (layers.color.resource, RW),
                (map.frame, R),
                (map.table, R),
                (map.pool, R),
                (stats, RW),
            ],
            [s.extent[0].div_ceil(8), s.extent[1].div_ceil(8), 1],
        );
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
