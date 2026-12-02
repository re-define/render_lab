//! Fixed low-detail caster silhouettes shared by both representations of a streamed region.
//! Light-space bins include off-camera casters and survive a placement's coarse/fine ID change.
use super::*;
use crate::{
    render::{MeshId, SceneLayers, post::ColorEncoding, vertex_matrix},
    scene::{Id, Mesh},
};
use meshoptimizer_rs::{Positions, Workspace, simplify_sloppy};
use std::collections::BTreeSet;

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
        let mut used = false;
        for (level, &origin) in self.origins.iter().enumerate() {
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
            let indices = if mesh.indices.len() > triangle_target * 3 {
                let reduced = simplify_sloppy(
                    &mesh.indices,
                    Positions::from_packed(&mesh.positions),
                    None,
                    triangle_target * 3,
                    1.0,
                    &mut workspace,
                )?;
                if reduced.indices.is_empty() {
                    mesh.indices.clone()
                } else {
                    reduced.indices
                }
            } else {
                mesh.indices.clone()
            };
            if indices.is_empty() {
                continue;
            }
            let range = [vertices.len().try_into()?, (indices.len() / 3).try_into()?];
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for &i in &indices {
                let p = Vec3::from(mesh.positions[i as usize]);
                lo = lo.min(p);
                hi = hi.max(p);
                vertices.push(p.extend(1.).to_array());
            }
            shapes.insert(
                id,
                Shape {
                    range,
                    bounds: (lo, hi),
                    indices,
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
        let ordinary_ids = s
            .scene
            .instances
            .iter()
            .map(|i| i.id)
            .collect::<BTreeSet<_>>();
        for proxy in s.region_proxies.iter().flat_map(|p| p.iter()) {
            if let Some(&id) = self.tags.get(&proxy.mesh)
                && !ordinary_ids.contains(&proxy.id)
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
