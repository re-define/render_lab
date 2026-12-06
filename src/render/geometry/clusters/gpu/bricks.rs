use super::*;

const METRICS: &[&str] = &[
    "Brick candidate pixels",
    "Brick LOD rejects",
    "Brick early depth rejects",
    "Brick DDA calls",
    "Brick DDA hits",
    "Brick atomic wins",
    "Mesh brick changed pixels",
    "Compute brick changed pixels",
    "Brick coverage differences",
    "Brick ID differences",
    "Brick depth differences over 1e-5",
    "Brick maximum depth difference bits",
    "Brick ID differences within one depth ULP",
    "Recovered brick candidate pixels",
    "Recovered brick DDA calls",
    "Brick rejects covered by triangle depth",
    "Brick rejects by voxel in another instance",
    "Brick rejects by another cluster in same instance",
    "Brick rejects by voxel in same cluster",
];

/// Keep the primary voxel winners across the HZB retest and merge with final triangle depth.
pub(super) struct SoftwareRaster {
    triangle_depth: Resource,
    pub(super) winners: Resource,
    ranges: Resource,
    job_hits: bool,
    metrics: Option<Resource>,
}

impl SoftwareRaster {
    pub fn new(
        g: &mut FrameGraph,
        t: &crate::render::visibility::VisibilityTargets,
        ranges: Option<Resource>,
        compare: bool,
    ) -> Self {
        let [w, h] = g.extent;
        let winners = g.local_buffer("Voxel depth and hit handles", w as usize * h as usize * 8);
        g.pass_in(
            PassPhase::Raster,
            "Main voxel brick visibility seed",
            Op::Compute {
                program: compute(
                    spirv!("brick_seed.comp"),
                    &[(t.depth, Access::ComputeSample), (winners, W)],
                    vec![],
                ),
                groups: [w.div_ceil(8), h.div_ceil(8), 1],
            },
        );
        Self {
            triangle_depth: t.depth,
            winners,
            job_hits: ranges.is_none(),
            ranges: ranges.unwrap_or_else(|| g.input("Visible-job voxel addressing", vec![0; 16])),
            metrics: compare
                .then(|| g.input("Voxel software raster counters", vec![0; 4 * METRICS.len()])),
        }
    }

    pub fn merge_post_depth(
        &self,
        g: &mut FrameGraph,
        t: &crate::render::visibility::VisibilityTargets,
    ) {
        let [w, h] = g.extent;
        g.pass_in(
            PassPhase::Raster,
            "Merge post triangle depth into voxel winners",
            Op::Compute {
                program: compute(
                    spirv!("brick_seed_merge.comp"),
                    &[(t.depth, Access::ComputeSample), (self.winners, RW)],
                    vec![],
                ),
                groups: [w.div_ceil(8), h.div_ceil(8), 1],
            },
        );
    }

    pub fn trace(&self, g: &mut FrameGraph, scene: &ClusterScene, jobs: &BrickJobs) {
        let palette = scene.palette.expect("brick assets carry a plant skeleton");
        let mut bindings = vec![
            (scene.assets, R),
            (scene.instances, R),
            (scene.view, R),
            (jobs.items, R),
            (palette, R),
            (self.ranges, R),
            (self.winners, RW),
        ];
        if let Some(metrics) = self.metrics {
            bindings.push((metrics, RW));
            bindings.push((self.triangle_depth, Access::ComputeSample));
        }
        let shader: &'static [u8] = if self.metrics.is_some() {
            spirv!("brick_raster_measure.comp")
        } else {
            spirv!("brick_raster.comp")
        };
        for (mut push, offset) in jobs.dispatches() {
            push.extend_from_slice(&u32::from(self.job_hits).to_ne_bytes());
            g.pass_in(
                PassPhase::Raster,
                if jobs.post {
                    "Post voxel brick visibility trace"
                } else {
                    "Main voxel brick visibility trace"
                },
                Op::ComputeIndirect {
                    program: compute(shader, &bindings, push),
                    args: jobs.args,
                    offset,
                },
            );
        }
    }

    pub fn finish(
        &self,
        g: &mut FrameGraph,
        t: &crate::render::visibility::VisibilityTargets,
        scene: &ClusterScene,
        jobs: &[BrickJobs; 2],
    ) {
        let [w, h] = g.extent;
        let pixels = w as usize * h as usize;
        let grid = [w.div_ceil(8), h.div_ceil(8), 1];
        let depth = g.local_buffer("Resolved voxel depth", pixels * 4);
        let sample = Access::ComputeSample;
        if let Some(metrics) = self.metrics {
            let ids = g.local_buffer("Resolved voxel visibility", pixels * 8);
            let resolve = if !self.job_hits {
                compute(
                    spirv!("brick_resolve.comp"),
                    &[
                        (t.ids, sample),
                        (self.winners, R),
                        (self.ranges, R),
                        (scene.instances, R),
                        (ids, W),
                        (depth, W),
                        (t.depth, sample),
                    ],
                    vec![],
                )
            } else {
                compute(
                    spirv!("brick_resolve_job.comp"),
                    &[
                        (scene.assets, R),
                        (scene.instances, R),
                        (scene.view, R),
                        (jobs[0].items, R),
                        (scene.palette.expect("brick assets have a palette"), R),
                        (self.winners, R),
                        (t.ids, sample),
                        (t.depth, sample),
                        (ids, W),
                        (depth, W),
                    ],
                    vec![],
                )
            };
            g.pass_in(
                PassPhase::Raster,
                "Final voxel brick visibility resolve",
                Op::Compute {
                    program: resolve,
                    groups: grid,
                },
            );
            // Replay the identical combined list against the same opaque triangles.
            let before = g.local_buffer("Pre-brick visibility IDs", pixels * 8);
            g.pass(
                "Save opaque IDs for raster comparison",
                Op::ReadPixels {
                    image: t.ids,
                    buffer: before,
                },
            );
            for phase in jobs {
                phase.draw_mesh(g, t, scene);
            }
            g.pass_in(
                PassPhase::Counters,
                "Compare same-list voxel IDs and depth",
                Op::Compute {
                    program: compute(
                        spirv!("brick_compare.comp"),
                        &[
                            (t.ids, sample),
                            (t.depth, sample),
                            (before, R),
                            (ids, R),
                            (depth, R),
                            (metrics, RW),
                        ],
                        vec![],
                    ),
                    groups: grid,
                },
            );
            g.pass(
                "Read voxel raster comparison",
                Op::Counters {
                    buffer: metrics,
                    first: 0,
                    labels: METRICS.to_vec(),
                },
            );
            for (name, buffer, image) in [
                ("Final voxel brick visibility publish IDs", ids, t.ids),
                ("Final voxel brick visibility publish depth", depth, t.depth),
            ] {
                g.pass_in(PassPhase::Raster, name, Op::WritePixels { buffer, image });
            }
            return;
        }
        // Fast path: write winning voxel IDs directly into the RG32UI visibility storage image,
        // eliminating the 8 Bpp staging buffer and full-screen WritePixels ID copy.
        let img_rw = Access::ComputeImageReadWrite;
        let resolve = if !self.job_hits {
            compute(
                spirv!("brick_resolve_direct.comp"),
                &[
                    (t.ids, img_rw),
                    (self.winners, R),
                    (self.ranges, R),
                    (scene.instances, R),
                    (depth, W),
                    (t.depth, sample),
                ],
                vec![],
            )
        } else {
            compute(
                spirv!("brick_resolve_job_direct.comp"),
                &[
                    (scene.assets, R),
                    (scene.instances, R),
                    (scene.view, R),
                    (jobs[0].items, R),
                    (scene.palette.expect("brick assets have a palette"), R),
                    (self.winners, R),
                    (t.ids, img_rw),
                    (t.depth, sample),
                    (depth, W),
                ],
                vec![],
            )
        };
        g.pass_in(
            PassPhase::Raster,
            "Final voxel brick visibility resolve",
            Op::Compute {
                program: resolve,
                groups: grid,
            },
        );
        g.pass_in(
            PassPhase::Raster,
            "Final voxel brick visibility publish depth",
            Op::WritePixels {
                buffer: depth,
                image: t.depth,
            },
        );
    }
}

pub(super) struct BrickJobs {
    items: Resource,
    args: Resource,
    pages: u32,
    bins: Resource,
    post: bool,
}

impl BrickJobs {
    pub(super) fn new(g: &mut FrameGraph, capacity: u32) -> Option<[Self; 2]> {
        if capacity == 0 {
            return None;
        }
        let items = g.append_list("Visible voxel brick jobs", 16 * capacity as usize);
        g.prefer_local_buffer(items);
        let pages = capacity.div_ceil(DRAW_PAGE_SIZE);
        Some([false, true].map(|post| Self {
            items,
            pages,
            post,
            args: arguments(g, "Voxel brick indirect arguments", pages),
            bins: g.input("Voxel depth bucket counts", vec![0; 256 * 4]),
        }))
    }

    pub(super) fn outputs(&self) -> [(Resource, Access); 3] {
        [(self.items, RW), (self.args, RW), (self.bins, RW)]
    }

    pub(super) fn order(&self, g: &mut FrameGraph) {
        let dispatch = g.local_buffer("Voxel bin scatter dispatch", 16);
        g.pass_in(
            PassPhase::Culling,
            "Prefix voxel depth bins",
            Op::Compute {
                program: compute(
                    spirv!("brick_bin_prefix.comp"),
                    &[(self.bins, RW), (dispatch, W)],
                    vec![],
                ),
                groups: [1, 1, 1],
            },
        );
        g.pass_in(
            PassPhase::Culling,
            "Order voxel jobs",
            Op::ComputeIndirect {
                program: compute(
                    spirv!("brick_bin_scatter.comp"),
                    &[(self.items, RW), (self.bins, RW)],
                    u32::from(self.post).to_ne_bytes().to_vec(),
                ),
                args: dispatch,
                offset: 0,
            },
        );
    }

    fn dispatches(&self) -> impl Iterator<Item = (Vec<u8>, u64)> {
        (0..self.pages).map(|page| {
            (
                bytemuck::bytes_of(&[page * DRAW_PAGE_SIZE, u32::from(self.post)]).to_vec(),
                16 * u64::from(page),
            )
        })
    }

    pub(super) fn draw_mesh(
        &self,
        g: &mut FrameGraph,
        t: &crate::render::visibility::VisibilityTargets,
        scene: &ClusterScene,
    ) {
        let palette = scene.palette.expect("brick assets carry a plant skeleton");
        for (push, offset) in self.dispatches() {
            g.pass_in(
                PassPhase::Raster,
                if self.post {
                    "Post voxel brick visibility"
                } else {
                    "Main voxel brick visibility"
                },
                Op::Draw {
                    program: Dispatch {
                        shader: Shader::Mesh(spirv!("brick.mesh"), spirv!("brick.frag")),
                        bindings: vec![
                            (scene.assets, Access::MeshFragment),
                            (scene.instances, M),
                            (scene.view, M),
                            (self.items, M),
                            (palette, M),
                        ],
                        push,
                    },
                    color: t.ids,
                    depth: t.depth,
                    clear: false,
                    count: DrawCount::MeshIndirect {
                        args: self.args,
                        offset,
                    },
                },
            );
        }
    }
}
