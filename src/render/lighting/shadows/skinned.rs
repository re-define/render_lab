//! Dynamic surface bounds and jobs contribute to the same directory as static silhouettes.
use super::*;
use crate::render::{Id, MeshId, RenderInstance, SurfaceBuffers};
const MAX_SKINNED_VSM_JOBS: u32 = 524_288;

fn mix_pose_hash(id: Id, mesh: MeshId, transform_version: u64, triangle_count: u32) -> u32 {
    let mut x = id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(mesh.0.wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ transform_version.rotate_left(17)
        ^ u64::from(triangle_count).wrapping_mul(0x94d0_49bb_1331_11eb);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as u32) | 1
}

#[derive(Default)]
pub(super) struct SkinnedJobs {
    vertices: Vec<crate::rdg::AddressEntry>,
    faces: Vec<Resource>,
    rows: Vec<[u32; 4]>,
}
impl SkinnedJobs {
    pub fn push(&mut self, inst: &RenderInstance, mesh: MeshId, surf: SurfaceBuffers) {
        if surf.vertex_count == 0 || surf.count == 0 {
            return;
        }
        if self.rows.is_empty() {
            self.rows.push([0, MAX_SKINNED_VSM_JOBS, 0, 0]);
        }
        let signature = mix_pose_hash(inst.id, mesh, inst.transform_version, surf.count);
        self.vertices.push(surf.vertex_address());
        self.faces.push(surf.faces);
        self.rows
            .push([surf.vertex_count, surf.count, signature, 0]);
    }
    pub fn raster(self, g: &mut FrameGraph, core: &VsmCore, bins: Resource) {
        let Self {
            vertices: vert_ptrs,
            faces: face_ptrs,
            mut rows,
        } = self;
        let active_count = vert_ptrs.len() as u32;
        if active_count == 0 {
            core.allocate_and_clear(g, bins);
            return;
        }
        // Size the job ring dynamically to the active skinned triangle budget (power-of-two
        // bucketed for stable RHI slot recycling) instead of unconditionally allocating 4 MiB.
        let total_chunks: u64 = rows[1..].iter().map(|r| u64::from(r[1].div_ceil(64))).sum();
        let max_jobs = (total_chunks.saturating_mul(8))
            .checked_next_power_of_two()
            .unwrap_or(u64::from(MAX_SKINNED_VSM_JOBS))
            .clamp(1024, u64::from(MAX_SKINNED_VSM_JOBS)) as u32;
        rows[0][0] = active_count;
        rows[0][1] = max_jobs;
        let vert_table = g.address_slice_table(vert_ptrs);
        let face_table = g.address_table(face_ptrs);
        let surfaces_buf = g.input(
            "Skinned VSM caster descriptors",
            bytemuck::cast_slice(&rows).to_vec(),
        );
        let bounds = g.local_buffer("Skinned VSM surface bounds", active_count as usize * 16);
        let jobs = g.local_buffer("Skinned VSM raster jobs", max_jobs as usize * 8);
        let job_count = g.input("Skinned VSM job count", vec![0; 4]);
        let job_indirect = g.input(
            "Skinned VSM raster indirect",
            bytemuck::cast_slice(&[64u32, 0, 1]).to_vec(),
        );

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
    }
}
