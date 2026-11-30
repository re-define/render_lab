//! Select a complete resident cut before rasterization. Test streaming demand against final view depth.
use super::*;
use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W};
pub(super) struct Cut {
    pub active: Resource,
    f: Resource,
    models: Resource,
    groups: Resource,
    stats: Resource,
    n: u32,
    n_groups: u32,
}
impl Cut {
    pub fn select(
        g: &mut FrameGraph,
        a: &Active,
        data: &cook::Cooked,
        oak: OakView,
        u: Resource,
    ) -> Result<Self> {
        let OakView {
            frame: f,
            models,
            stats,
            count: n,
        } = oak;
        ensure!(n <= 65535, "visible oak count exceeds dispatch Y limit");
        let n_groups = data.groups.len() as u32;
        let groups = root(g, "Forest DAG groups", &a.groups);
        let parents = root(g, "Forest DAG incoming edges", &a.parents);
        let order = root(g, "Forest DAG depth order", &a.order);
        let active = g.input(
            "Complete DAG cuts",
            vec![0; 4 * n.max(1) as usize * n_groups as usize],
        );
        if n > 0 {
            let nodes = root(g, "Oak spatial BVH", &a.nodes);
            let seeds = root(g, "Oak BVH subtrees", &a.seeds);
            let jobs = n
                .checked_mul((a.seeds.len() / 8).try_into()?)
                .context("forest BVH queue overflow")?;
            compute(
                g,
                "Traverse streamed oak BVH",
                spv!("forest_stream_bvh.comp"),
                &[
                    (f, R),
                    (models, R),
                    (nodes, R),
                    (seeds, R),
                    (active, RW),
                    (stats, RW),
                ],
                &[],
                [jobs.div_ceil(64), 1, 1],
            );
            for &(first, count) in &data.layers {
                compute(
                    g,
                    "Resolve forest DAG level",
                    spv!("forest_stream_cut.comp"),
                    &[
                        (f, R),
                        (groups, R),
                        (parents, R),
                        (order, R),
                        (u, R),
                        (active, RW),
                    ],
                    &[first, count],
                    [count.div_ceil(64), n, 1],
                );
            }
        }
        Ok(Self {
            active,
            f,
            models,
            groups,
            stats,
            n,
            n_groups,
        })
    }
    pub fn feedback(
        &self,
        g: &mut FrameGraph,
        deps: &Arc<[u8]>,
        depth: Resource,
        actor_depth: Option<Resource>,
        bits: Resource,
    ) {
        let Self {
            active,
            f,
            models,
            groups,
            stats,
            n,
            n_groups,
        } = *self;
        let [width, height] = g.extent;
        if n > 0 {
            let [dw, dh] = [width.div_ceil(4), height.div_ceil(4)];
            let cells = dw as usize * dh as usize
                + width.div_ceil(16) as usize * height.div_ceil(16) as usize;
            let hiz = g.local_buffer("Forest feedback Hi-Z", cells * 4);
            let mut inputs = vec![(depth, Access::ComputeSample), (hiz, W)];
            let reduce: &'static [u8] = if let Some(actor) = actor_depth {
                inputs.push((actor, Access::ComputeSample));
                spv!("forest_actor_depth.comp")
            } else {
                spv!("forest_stream_depth.comp")
            };
            compute(
                g,
                "Reduce forest feedback depth",
                reduce,
                &inputs,
                &[],
                [width.div_ceil(16), height.div_ceil(16), 1],
            );
            let demand = g.input("Visible canopy demand", vec![0; n_groups as usize * 4]);
            let dependencies = root(g, "Canopy refinement dependencies", deps);
            compute(
                g,
                "Request visible canopy refinements",
                spv!("forest_stream_feedback.comp"),
                &[
                    (f, R),
                    (models, R),
                    (groups, R),
                    (active, R),
                    (hiz, R),
                    (demand, RW),
                    (stats, RW),
                ],
                &[],
                [n_groups.div_ceil(64), n, 1],
            );
            compute(
                g,
                "Expand visible page dependencies",
                spv!("forest_stream_requests.comp"),
                &[
                    (groups, R),
                    (demand, R),
                    (dependencies, R),
                    (bits, RW),
                    (stats, RW),
                ],
                &[],
                [n_groups.div_ceil(64), 1, 1],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Vulkan 1.4 descriptor heaps"]
    fn requested_groups_only_replace_the_parent_when_over_budget_and_resident() -> Result<()> {
        let mut g = FrameGraph::new([4, 1]);
        let mut frame = [0u32; 40];
        frame[20..24].copy_from_slice(&[4, 1, 4, 0]);
        let f = g.input("camera", bytemuck::cast_slice(&frame).to_vec());
        let mut groups = [[0u32; 12]; 4];
        for (i, row) in groups.iter_mut().enumerate() {
            row[5] = i as u32;
        }
        let groups = g.input("groups", bytemuck::cast_slice(&groups).to_vec());
        let parents = g.input("no incoming edges", vec![0; 4]);
        let order = g.input("order", bytemuck::bytes_of(&[0u32, 1, 2, 3]).to_vec());
        let units = [[1u32, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]];
        let units = g.input("page bindings", bytemuck::cast_slice(&units).to_vec());
        let priorities = [224u32, 256, 257, 300].map(|p| p << 1);
        let cut = g.input("prefetch demand", bytemuck::bytes_of(&priorities).to_vec());
        compute(
            &mut g,
            "resolve resident cuts",
            spv!("forest_stream_cut.comp"),
            &[
                (f, R),
                (groups, R),
                (parents, R),
                (order, R),
                (units, R),
                (cut, RW),
            ],
            &[0, 4],
            [1, 1, 1],
        );
        g.set_output(cut);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let result = crate::rhi::Backend::open()?.execute(g.compile()?, &pool)?;
        let mut expected = priorities;
        expected[2] |= 1;
        assert_eq!(result.pixels, bytemuck::bytes_of(&expected));
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 descriptor heaps"]
    fn feedback_keeps_foreground_near_plane_and_depth_holes() -> Result<()> {
        let mut g = FrameGraph::new([16, 16]);
        g.display_extent = Some([4, 1]);
        let mut frame = bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()).to_vec();
        frame.extend_from_slice(bytemuck::bytes_of(&[0f32; 4]));
        frame.extend_from_slice(bytemuck::bytes_of(&[16u32, 16, 4, 1]));
        frame.extend_from_slice(bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()));
        let f = g.input("camera", frame);
        let models = g.input(
            "model",
            bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()).to_vec(),
        );
        let mut records = Vec::new();
        for sphere in [
            [-0.5f32, -0.5, 0.8, 0.02],
            [-0.5, -0.5, 0.2, 0.02],
            [0., 0., 0.99, 0.05],
            [0.75, 0.75, 0.2, 0.02],
        ] {
            records.extend(sphere.map(f32::to_bits));
            records.extend([0u32; 8]);
        }
        let groups = g.input("groups", bytemuck::cast_slice(&records).to_vec());
        let cut = g.input("cut", bytemuck::bytes_of(&[200u32; 4]).to_vec());
        let mut z = [0.5f32; 17];
        z[15] = 0.;
        z[16] = 0.;
        let hiz = g.input("depth", bytemuck::bytes_of(&z).to_vec());
        let demand = g.input("demand", vec![0; 16]);
        let stats = g.input("stats", vec![0; 84]);
        compute(
            &mut g,
            "check feedback",
            spv!("forest_stream_feedback.comp"),
            &[
                (f, R),
                (models, R),
                (groups, R),
                (cut, R),
                (hiz, R),
                (demand, RW),
                (stats, RW),
            ],
            &[],
            [1, 1, 1],
        );
        g.set_output(demand);
        let tasks = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let frame = crate::rhi::Backend::open()?.execute(g.compile()?, &tasks)?;
        assert_eq!(frame.pixels, bytemuck::bytes_of(&[100u32, 0, 100, 100]));
        Ok(())
    }
}
