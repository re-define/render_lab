//! Nearby facade bays share atomic vertex/index page pairs. The resident block is drawable at every residency level.
use super::{
    architecture::{self, Bay, Building, STYLES},
    blocks::Primitives,
};
use crate::{
    rdg::{Access, Dispatch, Op, Shader},
    render::{
        DrawContext, FrameGraph, Geometry, MeshTemplate, MotionSource, OrdinaryDrawList, Snapshot,
        SurfaceBuffers, spirv,
    },
    scene::{Id, World},
    streaming::{PAGE_BYTES, Package, Streamer},
};
use anyhow::{Result, ensure};
use glam::Vec3;
use sha2::{Digest, Sha256};
use std::sync::Mutex;

struct Block {
    owner: Id,
    center: Vec3,
    radius: f32,
    bays: Vec<Bay>,
}
struct Detail {
    bounds: MeshTemplate,
    triangles: u32,
}
pub(super) struct FacadePages {
    blocks: Vec<Block>,
    templates: Vec<Detail>,
    stream: Mutex<Streamer>,
}
// World-space deviation of the fine silhouette evaluated in pixels. Prefetch starts ahead of drawing.
const DETAIL_ERROR: f32 = 0.085;
const PREFETCH_PIXELS: f32 = 0.55;
const DRAW_PIXELS: f32 = 1.15;
const FULL_RELIEF_PIXELS: f32 = 1.75;

fn relief_matrix(base: glam::Mat4, eye: Vec3, focal: f32) -> glam::Mat4 {
    let p = base.w_axis.truncate() + base.y_axis.truncate() * 0.5;
    let pixels = focal / eye.distance(p).max(1.);
    let t = ((pixels - DRAW_PIXELS) / (FULL_RELIEF_PIXELS - DRAW_PIXELS)).clamp(0., 1.);
    let z_scale = 0.25 + 0.75 * t * t * (3. - 2. * t);
    base * glam::Mat4::from_scale(Vec3::new(1., 1., z_scale))
}
impl FacadePages {
    pub fn open(world: &World) -> Result<Self> {
        let mut blocks = Vec::new();
        for &owner in world.entities.component_owners(architecture::PARCELS) {
            let mut bays = Vec::new();
            let buildings: Vec<Building> = serde_json::from_value(
                world.entities[&owner].components[architecture::PARCELS].clone(),
            )?;
            for b in buildings {
                b.bays(&mut bays);
            }
            if bays.is_empty() {
                continue;
            }
            let (min, max) = bays.iter().fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(min, max), b| {
                    let p = b.model.w_axis.truncate();
                    (min.min(p), max.max(p))
                },
            );
            blocks.push(Block {
                owner,
                center: (min + max) * 0.5,
                radius: (max - min).length() * 0.5 + 4.,
                bays,
            });
        }
        let parts = Primitives::new();
        let mut templates = Vec::new();
        let mut levels = Vec::new();
        let mut hash = Sha256::new();
        for i in 0..STYLES {
            let mesh = architecture::ornament(i, &parts);
            let (vertices, faces) = crate::render::visibility_mesh(&mesh);
            let v = bytemuck::cast_slice(&vertices);
            let f = bytemuck::cast_slice(&faces);
            ensure!(
                v.len() <= PAGE_BYTES && f.len() <= PAGE_BYTES,
                "facade detail exceeds a page pair"
            );
            let mut bytes = vec![0; PAGE_BYTES];
            bytes[..v.len()].copy_from_slice(v);
            bytes.extend_from_slice(f);
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(&bytes);
            levels.push(vec![vec![0; 4], bytes]);
            templates.push(Detail {
                bounds: MeshTemplate::new(&mesh),
                triangles: faces.len().try_into()?,
            });
        }
        let path = crate::assets::cache_dir()
            .join("city-facades")
            .join(format!("{:x}.pages", hash.finalize()));
        let pkg = if path.with_extension("index").is_file() {
            Package::open(&path)?
        } else {
            Package::cook(&path, levels)?
        };
        let policy = crate::streaming::settings::Settings::load()?;
        Ok(Self {
            blocks,
            templates,
            stream: Mutex::new(Streamer::with_policy(vec![pkg], policy.pages, policy)?),
        })
    }
    pub fn draw(&self, g: &mut FrameGraph, t: &mut DrawContext, s: &Snapshot) -> Result<()> {
        let mut stream = self.stream.lock().unwrap();
        let view = g.bind_stream(&mut stream, s);
        let feedback = g.stream_request_buffer(&stream);
        let mut requests = Vec::new();
        let mut drawn = 0u32;
        let mut triangles = 0u32;
        let mut draws = OrdinaryDrawList::default();
        let eye = s.camera.eye();
        let vp = s.camera.view_projection(s.extent);
        let focal = s.extent[1] as f32 * DETAIL_ERROR / (2. * 25f32.to_radians().tan());
        let mut resident = 0u32;
        let pages: Vec<_> = view
            .parts
            .iter()
            .map(|part| {
                part.as_ref().filter(|b| b.level == 1).map(|b| {
                    resident += 1;
                    let first = b.first_page as usize;
                    let entries = &g.addresses[&view.table];
                    (entries[first].resource, entries[first + 1].resource)
                })
            })
            .collect();
        for block in &self.blocks {
            let Ok(slot) = s
                .scene
                .instances
                .binary_search_by_key(&block.owner, |x| x.id)
            else {
                continue;
            };
            let owner = &s.scene.instances[slot];
            let center = owner.model.transform_point3(block.center);
            let scale = owner
                .model
                .x_axis
                .truncate()
                .length()
                .max(owner.model.y_axis.truncate().length())
                .max(owner.model.z_axis.truncate().length());
            if center.distance(eye) > block.radius * scale + focal / PREFETCH_PIXELS {
                continue;
            }
            let prev_eye = s.temporal.as_ref().map(|f| f.previous_camera.eye());
            for bay in &block.bays {
                let raw_model = owner.model * bay.model;
                let p = raw_model.w_axis.truncate() + raw_model.y_axis.truncate() * 0.5;
                let delta = eye - p;
                let clip = vp * p.extend(1.);
                // Keep intersecting bays at screen edges, including any part crossing the near plane.
                let margin = 5. * scale;
                if clip.w < -margin
                    || clip.x.abs() > clip.w + margin * 2.2
                    || clip.y.abs() > clip.w + margin * 2.2
                    || delta.dot(raw_model.z_axis.truncate()) < -margin
                {
                    continue;
                }
                let d = delta.length().max(1.);
                if d > focal / PREFETCH_PIXELS + margin {
                    continue;
                }
                requests.push(p.extend(bay.style as f32).to_array());
                let Some((vertices, faces)) = pages[bay.style] else {
                    continue;
                };
                if focal / d < DRAW_PIXELS {
                    continue;
                }
                let model = relief_matrix(raw_model, eye, focal);
                let meta = &self.templates[bay.style];
                let mat = t.materials.material(s, owner, model)?;
                let history = s.surface_history(owner)?.map(|h| {
                    let src = h.previous.map_or(MotionSource::Unavailable, |i| {
                        let old_base = i.model * bay.model;
                        let old_model = relief_matrix(old_base, prev_eye.unwrap_or(eye), focal);
                        MotionSource::rigid(model, old_model)
                    });
                    (h, src)
                });
                let item = t.records.register_scene(
                    g,
                    &mut t.materials,
                    s,
                    owner,
                    mat,
                    Geometry {
                        vertices: vertices.into(),
                        indices: faces,
                        clusters: None,
                        pages: None,
                    },
                    history,
                )?;
                draws.push(
                    SurfaceBuffers::new(vertices, faces, meta.triangles, model),
                    item,
                    &meta.bounds,
                    false,
                );
                drawn += 1;
                triangles += meta.triangles;
            }
        }
        if !requests.is_empty() {
            let data = g.input(
                "Facade feedback candidates",
                bytemuck::cast_slice(&requests).to_vec(),
            );
            let push = [
                eye.x.to_bits(),
                eye.y.to_bits(),
                eye.z.to_bits(),
                focal.to_bits(),
                requests.len().try_into()?,
            ];
            g.pass(
                "Request facade detail pages",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(spirv!("city_feedback.comp")),
                        bindings: vec![
                            (data, Access::ComputeRead),
                            (feedback, Access::ComputeReadWrite),
                        ],
                        push: bytemuck::bytes_of(&push).to_vec(),
                    },
                    groups: [(requests.len() as u32).div_ceil(64), 1, 1],
                },
            );
        }
        g.observe_stream_requests(&stream, feedback, s.secondary_view);
        let totals = [drawn, triangles, resident, view.uploads as u32];
        let stats = g.input(
            "City facade detail statistics",
            bytemuck::bytes_of(&totals).to_vec(),
        );
        g.pass(
            "Read city facade geometry",
            Op::Counters {
                buffer: stats,
                first: 0,
                labels: vec![
                    "Fine facade bays",
                    "Fine facade triangles",
                    "Resident facade styles",
                    "Facade page uploads",
                ],
            },
        );
        draws.emit(g, &mut t.targets, s)
    }
}
