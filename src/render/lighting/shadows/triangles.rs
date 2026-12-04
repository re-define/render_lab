use super::{
    Bin, CasterSource, GRID, LEVELS, PAGES, PageKey, VirtualShadowMap, VsmConfig, VsmCore,
    bin_footprint, dispatch_vsm_compute,
};
use crate::{
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader},
    render::{FrameGraph, Id, Mat4, MeshId, RenderInstance, Snapshot, spirv as spv, vertex_matrix},
};
use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W};
use anyhow::{Context, Result};
use glam::{Vec2, Vec3};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

fn solid_caster(s: &Snapshot, instance: &RenderInstance) -> bool {
    s.scene.shadow_mesh(instance).is_some()
}

const MAX_SKINNED_VSM_JOBS: u32 = 524_288;

fn mix_pose_hash(id: Id, mesh: MeshId, transform_version: u64, palette_ptr: usize) -> u32 {
    let mut x = id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(mesh.0.wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ transform_version.rotate_left(17)
        ^ (palette_ptr as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as u32) | 1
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
/// Uses GPU-driven surface bounds + dirty-page raster jobs when GPU-skinned surfaces are available,
/// falling back to 8-triangle SIMD CPU batches (`vsm_raster_triangles.comp`) otherwise.
pub struct TriangleCasters {
    cfg: VsmConfig,
    anchor: Option<[i64; 2]>,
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
            anchor: None,
            cached_poses: HashMap::new(),
            signatures: Vec::new(),
            vertices: bytemuck::cast_slice(&[[0.0f32; 4]; 24]).into(),
            bins: BTreeMap::new(),
            revision: 1,
        }
    }

    fn world_offset(&mut self, origin: [i64; 2]) -> Vec3 {
        let anchor = match self.anchor {
            Some(a) if (origin[0] - a[0]).abs() <= 512 && (origin[1] - a[1]).abs() <= 512 => a,
            _ => {
                self.cached_poses.clear();
                self.signatures.clear();
                *self.anchor.insert(origin)
            }
        };
        crate::scene::regions::cell_offset(origin, anchor)
    }

    pub fn refresh_instances(
        &mut self,
        s: &Snapshot,
        include: impl Fn(&RenderInstance) -> bool,
    ) -> Result<()> {
        let world_offset = self.world_offset(s.region_origin);
        let offset_m = Mat4::from_translation(world_offset);
        let basis = self.cfg.light_space();
        let cam_xy = basis
            .transform_point3(s.camera.eye() + world_offset)
            .truncate();
        let max_half_span = self.cfg.page_width(LEVELS - 1) * (GRID as f32 * 0.5 + 1.5);

        let mut active_keys = Vec::new();
        for instance in s.scene.instances.iter() {
            if !include(instance) || !solid_caster(s, instance) {
                continue;
            }
            let palette_ptr = instance
                .palette
                .as_ref()
                .map_or(0usize, |p| Arc::as_ptr(p) as *const () as usize);
            let pose_tag = (instance.transform_version, palette_ptr);
            let mesh_id = s.scene.shadow_mesh(instance).unwrap();
            let cache_key = (instance.id, mesh_id);
            let needs_pose = self
                .cached_poses
                .get(&cache_key)
                .is_none_or(|c| c.pose_tag != pose_tag);
            if needs_pose {
                let asset = &s.scene.meshes[&mesh_id];
                let mesh = &asset.mesh;
                let world_palette: Option<Vec<Mat4>> = instance.palette.as_ref().map(|pal| {
                    let root = offset_m * instance.palette_root;
                    pal.iter().map(|&m| root * m).collect()
                });
                let anchored_model = offset_m * instance.model;
                let mut light_positions = Vec::with_capacity(mesh.positions.len());
                let mut lo_xy = Vec2::splat(f32::INFINITY);
                let mut hi_xy = Vec2::splat(f32::NEG_INFINITY);
                for (k, &pos) in mesh.positions.iter().enumerate() {
                    let world_m = vertex_matrix(mesh, k, anchored_model, world_palette.as_deref())?;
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
                bin_footprint(self.cfg, &mut next_bins, b_min, b_max, global_batch);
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
        let mut can_use_gpu_skinned =
            !g.geometry.skinned_surfaces.is_empty() || !g.geometry.culled_skinned.is_empty();
        let mut any_included = false;
        if can_use_gpu_skinned {
            for inst in s.scene.instances.iter() {
                if include(inst) && solid_caster(s, inst) {
                    any_included = true;
                    if s.scene.shadow_mesh(inst) != Some(inst.mesh)
                        || !g.geometry.skinned_surfaces.contains_key(&inst.id)
                            && !g.geometry.culled_skinned.contains(&inst.id)
                    {
                        can_use_gpu_skinned = false;
                        break;
                    }
                }
            }
        }
        let world_offset = self.world_offset(s.region_origin);
        if can_use_gpu_skinned && any_included {
            return Ok(self.install_gpu_skinned(
                g,
                s,
                generation,
                world_offset,
                include,
                depths,
                stats,
            ));
        }
        self.refresh_instances(s, |instance| {
            include(instance) && !g.geometry.culled_skinned.contains(&instance.id)
        })?;
        Ok(super::install_vsm_passes_anchored(
            g,
            s,
            self.cfg,
            generation,
            world_offset,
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

    #[allow(clippy::too_many_arguments)]
    fn install_gpu_skinned(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        generation: u64,
        world_offset: Vec3,
        include: impl Fn(&RenderInstance) -> bool,
        depths: (Resource, Option<Resource>),
        stats: Option<Resource>,
    ) -> VirtualShadowMap {
        let mut vert_ptrs = Vec::new();
        let mut face_ptrs = Vec::new();
        let mut surface_rows = vec![[0u32, MAX_SKINNED_VSM_JOBS, 0, 0]];

        for inst in s.scene.instances.iter() {
            if !include(inst) || !solid_caster(s, inst) {
                continue;
            }
            let Some(&surf) = g.geometry.skinned_surfaces.get(&inst.id) else {
                continue;
            };
            let vert_count = surf.vertex_count;
            if vert_count == 0 || surf.count == 0 {
                continue;
            }
            let palette_ptr = inst
                .palette
                .as_ref()
                .map_or(0usize, |p| Arc::as_ptr(p) as *const () as usize);
            let pose_hash = mix_pose_hash(
                inst.id,
                inst.mesh,
                inst.transform_version
                    ^ u64::from(vert_count).rotate_left(32)
                    ^ u64::from(surf.count),
                palette_ptr,
            );
            vert_ptrs.push(surf.vertex_address());
            face_ptrs.push(surf.faces);
            surface_rows.push([vert_count, surf.count, pose_hash, 0]);
        }

        let active_count = (surface_rows.len() - 1) as u32;
        if active_count == 0 {
            let empty_bins = BTreeMap::new();
            return super::install_vsm_passes_anchored(
                g,
                s,
                self.cfg,
                generation,
                world_offset,
                CasterSource {
                    bins_map: &empty_bins,
                    vertices_bytes: &self.vertices,
                    resident_vertices: false,
                    raster_shader: spv!("vsm_raster_triangles.comp"),
                },
                depths,
                stats,
            );
        }
        surface_rows[0][0] = active_count;

        let core =
            VsmCore::prepare_anchored(g, s, self.cfg, generation, stats, world_offset, |_, _| {});
        let vert_table = g.address_slice_table(vert_ptrs);
        let face_table = g.address_table(face_ptrs);
        let surfaces_buf = g.input(
            "Skinned VSM caster descriptors",
            bytemuck::cast_slice(&surface_rows).to_vec(),
        );
        let bounds = g.local_buffer("Skinned VSM surface bounds", active_count as usize * 16);
        let bins = g.input("Virtual shadow caster ranges", vec![0; PAGES * 16]);
        let jobs = g.local_buffer("Skinned VSM raster jobs", MAX_SKINNED_VSM_JOBS as usize * 8);
        let job_count = g.input("Skinned VSM job count", vec![0; 4]);
        let job_indirect = g.input(
            "Skinned VSM raster indirect",
            bytemuck::cast_slice(&[64u32, 0, 1]).to_vec(),
        );

        core.mark_receivers(g, s, depths);
        dispatch_vsm_compute(
            g,
            "VSM bound skinned casters",
            spv!("vsm_skin_bounds.comp"),
            &[
                (core.frame, R),
                (vert_table, R),
                (surfaces_buf, R),
                (bounds, W),
                (bins, RW),
            ],
            [active_count, 1, 1],
        );
        core.allocate_and_clear(g, bins);
        dispatch_vsm_compute(
            g,
            "VSM build dirty raster jobs",
            spv!("vsm_skin_jobs.comp"),
            &[
                (core.frame, R),
                (core.dirty, R),
                (core.stats, R),
                (surfaces_buf, R),
                (bounds, R),
                (jobs, W),
                (job_count, RW),
                (job_indirect, RW),
            ],
            [active_count.div_ceil(64), 1, 1],
        );
        g.pass_in(
            PassPhase::Lighting,
            "VSM rasterize dirty pages",
            Op::ComputeIndirect {
                program: Dispatch {
                    shader: Shader::Compute(spv!("vsm_raster_skinned.comp")),
                    bindings: vec![
                        (core.frame, R),
                        (core.dirty, R),
                        (vert_table, R),
                        (face_table, R),
                        (surfaces_buf, R),
                        (jobs, R),
                        (job_count, R),
                        (core.pool, RW),
                    ],
                    push: vec![],
                },
                args: job_indirect,
                offset: 0,
            },
        );
        core.output()
    }
}
