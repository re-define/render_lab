//! Group jobs by the actual buffers a raster pass can read. Each job fits at most two pages.
use super::*;
use crate::{
    render::StreamView,
    streaming::{Binding, PAGE_BYTES},
};
use std::collections::BTreeMap;

const NONE: u32 = u32::MAX;
const WORDS: u32 = (PAGE_BYTES / 4) as u32;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Sources {
    brick: bool,
    first: Resource,
    next: Resource,
}

struct Draw {
    sources: Sources,
    first_job: u32,
}

pub(super) struct Batches {
    root: Resource,
    // Per chunk: offset in first buffer and index of the append counter.
    routing: Vec<[u32; 2]>,
    ranges: Vec<[u32; 4]>,
    // Per source pair: first job, first indirect command, capacity, append counter.
    bins: Vec<[u32; 4]>,
    draws: Vec<Draw>,
    capacity: u32,
}

impl Batches {
    fn build<P: Copy + Into<crate::rdg::AddressEntry>>(
        data: &cook::Cooked,
        parts: &[Option<Binding>],
        pages: &[P],
        root: Resource,
        empty: Resource,
        instances: u32,
    ) -> Result<Self> {
        let mut ids = BTreeMap::new();
        let mut bins = Vec::<[u32; 4]>::new();
        let mut routing = Vec::with_capacity(data.chunks.len());
        for &[owner, _, offset, meta] in &data.chunks {
            let brick = meta & cook::BRICK != 0;
            let words = if brick {
                (meta & !cook::BRICK) >> 8
            } else {
                meta * 12
            };
            ensure!((1..=WORDS).contains(&words), "invalid raster packet length");
            let (unit, start) = if owner == NONE {
                (NONE, 0)
            } else {
                let group = &data.groups[owner as usize];
                (group[5], group[6])
            };
            let (first, next, local) = if unit == NONE {
                let local = start
                    .checked_add(offset)
                    .context("root word offset overflow")?;
                ensure!(
                    u64::from(local) + u64::from(words) <= data.roots.len() as u64,
                    "packet exceeds pinned geometry"
                );
                (root, empty, local)
            } else {
                let binding = parts
                    .get(unit as usize)
                    .and_then(|p| *p)
                    .context("missing canopy unit")?;
                if binding.level == 0 {
                    routing.push([0, NONE]);
                    continue;
                }
                ensure!(
                    u64::from(offset) + u64::from(words) <= binding.payload_words as u64,
                    "packet exceeds resident unit"
                );
                let word = binding
                    .word_offset
                    .checked_add(offset)
                    .context("page word offset overflow")?;
                let slot = binding.first_page as usize + (word / WORDS) as usize;
                let local = word % WORDS;
                let first = pages
                    .get(slot)
                    .copied()
                    .context("missing first geometry page")?
                    .into()
                    .resource;
                let next = if words > WORDS - local {
                    pages
                        .get(slot + 1)
                        .copied()
                        .context("missing geometry page continuation")?
                        .into()
                        .resource
                } else {
                    empty
                };
                (first, next, local)
            };
            let src = Sources { brick, first, next };
            let bin = *ids.entry(src).or_insert_with(|| {
                bins.push([0; 4]);
                bins.len() - 1
            });
            bins[bin][2] = bins[bin][2]
                .checked_add(instances)
                .context("geometry bin overflow")?;
            routing.push([local, bin as u32]);
        }
        let mut capacity = 0u32;
        let mut draws = Vec::new();
        for (src, i) in ids {
            let b = &mut bins[i];
            b[0] = capacity;
            b[1] = draws.len().try_into()?;
            // Keep the trunk draw for attachment clearing in a grass-only view.
            let count = if instances == 0 {
                u32::from(!src.brick && draws.is_empty())
            } else {
                b[2].div_ceil(DRAW_PAGE_CHUNKS)
            };
            capacity = capacity
                .checked_add(b[2])
                .context("forest draw list overflow")?;
            for page in 0..count {
                draws.push(Draw {
                    sources: src,
                    first_job: b[0] + page * DRAW_PAGE_CHUNKS,
                });
            }
        }
        ensure!(
            draws.first().is_some_and(|d| !d.sources.brick),
            "forest lacks pinned trunk"
        );
        // Every lane in a range shares the same DAG replacement decision.
        let mut ranges = Vec::<[u32; 4]>::new();
        for (i, (chunk, route)) in data.chunks.iter().zip(&routing).enumerate() {
            if route[1] == NONE {
                continue;
            }
            if let Some([owner, child, first, count]) = ranges.last_mut()
                && (*owner, *child) == (chunk[0], chunk[1])
                && *first + *count == i as u32
                && *count < 64
            {
                *count += 1;
            } else {
                ranges.push([chunk[0], chunk[1], i as u32, 1]);
            }
        }
        Ok(Self {
            root,
            routing,
            ranges,
            bins,
            draws,
            capacity,
        })
    }
    pub(super) fn install(
        g: &mut FrameGraph,
        data: &cook::Cooked,
        view: &StreamView,
        root: Resource,
        oak: OakView,
        chunks: Resource,
        active: Resource,
    ) -> Result<(Self, Resource, Resource)> {
        let OakView {
            frame: f,
            count: instances,
            stats,
            ..
        } = oak;
        let empty = g.input("Empty geometry continuation", vec![0; 4]);
        let layout = Self::build(
            data,
            &view.parts,
            &g.addresses[&view.table],
            root,
            empty,
            instances,
        )?;
        let jobs = if layout.capacity == 0 {
            g.input("Visible oak draw chunks", vec![0; 16])
        } else {
            g.local_buffer("Visible oak draw chunks", 16 * layout.capacity as usize)
        };
        let args = g.input(
            "Forest mesh draw count",
            bytemuck::cast_slice(&vec![[0u32, 1, 1, 0]; layout.draws.len()]).to_vec(),
        );
        if instances > 0 {
            let routing = g.input(
                "Resident chunk routing",
                bytemuck::cast_slice(&layout.routing).to_vec(),
            );
            let bins = g.input(
                "Forest page draw bins",
                bytemuck::cast_slice(&layout.bins).to_vec(),
            );
            use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W};
            let cap = (layout.ranges.len() as u32)
                .checked_mul(instances)
                .context("forest range overflow")?;
            ensure!(
                cap <= 256 * 65535,
                "forest range list exceeds indirect dispatch limits"
            );
            let ranges = g.input(
                "Resident packet ranges",
                bytemuck::cast_slice(&layout.ranges).to_vec(),
            );
            let work = g.local_buffer("Selected forest packet ranges", 16 * cap.max(1) as usize);
            let count = g.input("Selected range count", vec![0; 4]);
            let dispatch = g.input(
                "Forest range dispatch",
                bytemuck::bytes_of(&[0u32, 1, 1]).to_vec(),
            );
            compute(
                g,
                "Compact visible forest ranges",
                spv!("forest_stream_ranges.comp"),
                &[
                    (f, R),
                    (ranges, R),
                    (active, R),
                    (work, W),
                    (count, RW),
                    (dispatch, RW),
                ],
                &[],
                [(layout.ranges.len() as u32).div_ceil(64), instances, 1],
            );
            let bindings = vec![
                (f, R),
                (chunks, R),
                (work, R),
                (jobs, W),
                (args, RW),
                (stats, RW),
                (routing, R),
                (bins, RW),
                (count, R),
            ];
            g.pass(
                "Emit resident forest cut",
                Op::ComputeIndirect {
                    program: Dispatch {
                        shader: Shader::Compute(spv!("forest_stream_draws.comp")),
                        bindings,
                        push: DRAW_PAGE_CHUNKS.to_le_bytes().to_vec(),
                    },
                    args: dispatch,
                    offset: 0,
                },
            );
        }
        Ok((layout, jobs, args))
    }
    pub(super) fn rasterize(
        &self,
        g: &mut FrameGraph,
        brick: bool,
        oak: OakView,
        jobs: Resource,
        args: Resource,
        (color, depth): (Resource, Resource),
    ) {
        let OakView {
            frame: f, models, ..
        } = oak;
        let (name, shader, read) = if brick {
            (
                "Rasterize resident voxel bricks",
                Shader::Mesh(spv!("forest_brick.mesh"), spv!("forest_brick.frag")),
                Access::MeshFragment,
            )
        } else {
            (
                "Draw resident oak clusters",
                Shader::Mesh(spv!("forest_stream.mesh"), spv!("forest_stream.frag")),
                Access::Mesh,
            )
        };
        for (i, d) in self
            .draws
            .iter()
            .enumerate()
            .filter(|(_, d)| d.sources.brick == brick)
        {
            g.pass(
                name,
                Op::Draw {
                    program: Dispatch {
                        shader,
                        bindings: vec![
                            (f, read),
                            (models, read),
                            (jobs, Access::Mesh),
                            (d.sources.first, read),
                            (d.sources.next, read),
                        ],
                        push: if brick {
                            let material = if d.sources.first == self.root {
                                4u32
                            } else {
                                5
                            };
                            bytemuck::cast_slice(&[d.first_job, material]).to_vec()
                        } else {
                            d.first_job.to_le_bytes().to_vec()
                        },
                    },
                    color,
                    depth,
                    clear: i == 0,
                    count: DrawCount::MeshIndirect {
                        args,
                        offset: 16 * i as u64,
                    },
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn page_crossing_stays_in_one_unit_and_voxels_draw_last() -> Result<()> {
        let mut group = [0; 12];
        group[5] = 0;
        let data = cook::Cooked {
            groups: vec![group],
            chunks: vec![
                [NONE, NONE, 0, 1],
                [0, NONE, WORDS - 8, cook::BRICK | (10 << 8) | 1],
            ],
            parents: vec![],
            order: vec![],
            layers: vec![],
            roots: vec![0; 12],
        };
        let root = Resource(1);
        let empty = Resource(2);
        let pages = [Resource(3), Resource(4)];
        let mut unit = Binding {
            level: 1,
            first_page: 0,
            word_offset: 0,
            payload_words: WORDS as usize + 2,
        };
        let build = |u: Binding, n| Batches::build(&data, &[Some(u)], &pages, root, empty, n);
        let b = build(unit, DRAW_PAGE_CHUNKS + 1)?;
        assert_eq!(b.routing[1][0], WORDS - 8);
        assert_eq!(b.draws.len(), 4);
        assert!(!b.draws[1].sources.brick && b.draws[2].sources.brick);
        assert_eq!(
            (b.draws[2].sources.first, b.draws[2].sources.next),
            (pages[0], pages[1])
        );
        assert_eq!(b.draws[3].first_job, b.capacity - 1);
        assert_eq!(build(unit, 0)?.draws.len(), 1);
        unit.payload_words -= 1;
        assert!(build(unit, 1).is_err());
        unit.level = 0;
        let b = build(unit, 1)?;
        assert_eq!(b.routing[1][1], NONE);
        assert_eq!(b.draws.len(), 1);
        Ok(())
    }
    const PROBE_UV: u32 = 0x3800_3400;
    fn crossing_brick_graph(instances: u32) -> Result<(FrameGraph, [Resource; 3])> {
        let mut g = FrameGraph::new([16, 16]);
        let mut group = [0; 12];
        group[5] = 0;
        let data = cook::Cooked {
            groups: vec![group],
            chunks: vec![
                [NONE, NONE, 0, 1],
                [0, NONE, WORDS - 5, cook::BRICK | (10 << 8) | 1],
            ],
            parents: vec![],
            order: vec![],
            layers: vec![],
            roots: vec![0; 12],
        };
        // The brick origin and size end page one. Both masks and the surface attributes live on page two.
        let mut first_words = vec![0u32; WORDS as usize];
        first_words[WORDS as usize - 5..].copy_from_slice(&[
            1,
            (-0.5f32).to_bits(),
            (-0.5f32).to_bits(),
            0,
            1f32.to_bits(),
        ]);
        let first = g.input(
            "First geometry page",
            bytemuck::cast_slice(&first_words).to_vec(),
        );
        let next = g.input(
            "Geometry continuation",
            bytemuck::cast_slice(&[1u32, 0, 0x007f0000, PROBE_UV, 63 << 13]).to_vec(),
        );
        let table = g.address_table(vec![first, next]);
        let view = StreamView {
            generation: 0,
            table,
            uploads: 0,
            stats: Default::default(),
            parts: vec![Some(Binding {
                level: 1,
                first_page: 0,
                word_offset: 0,
                payload_words: WORDS as usize + 5,
            })],
        };
        let root = g.input("root", vec![0; 48]);
        let eye = Vec3::Z * 4.;
        let vp = crate::render::perspective_reverse_rh(55f32.to_radians(), 1., 0.1, 30.)
            * Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let mut params = bytemuck::cast_slice(&vp.to_cols_array()).to_vec();
        params.extend_from_slice(bytemuck::bytes_of(&eye.extend(1.).to_array()));
        params.extend_from_slice(bytemuck::bytes_of(&[16u32, 16, 1, 2]));
        params.extend_from_slice(bytemuck::bytes_of(&vp.inverse().to_cols_array()));
        let f = g.input("camera", params);
        let models = g.input(
            "models",
            bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()).to_vec(),
        );
        let chunks = g.input("chunks", bytemuck::cast_slice(&data.chunks).to_vec());
        let active = g.input("active", 1u32.to_le_bytes().to_vec());
        let stats = g.input("stats", vec![0; 72]);
        let oak = OakView {
            frame: f,
            models,
            stats,
            count: instances,
        };
        let (b, jobs, args) = Batches::install(&mut g, &data, &view, root, oak, chunks, active)?;
        let color = g.resource("visibility", Storage::Color);
        let depth = g.resource("depth", Storage::Depth);
        for brick in [false, true] {
            b.rasterize(&mut g, brick, oak, jobs, args, (color, depth));
        }
        let out = g.input("Observed visibility", vec![0; 16 * 16 * 8]);
        g.pass(
            "Read brick visibility",
            Op::ReadPixels {
                image: color,
                buffer: out,
            },
        );
        g.pass(
            "Observe center pixel",
            Op::Counters {
                buffer: out,
                first: (8 * 16 + 8) * 2,
                labels: vec!["center material", "center UV"],
            },
        );
        g.set_output(out);
        Ok((g, [first, next, table]))
    }
    #[test]
    #[ignore = "requires Vulkan 1.4 descriptor heaps and mesh shading"]
    fn spanning_brick_renders_the_second_page_attribute() -> Result<()> {
        let (g, _) = crossing_brick_graph(1)?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let f = crate::rhi::Backend::open()?.execute(g.compile()?, &workers)?;
        assert_eq!(f.counters["center material"] & 255, 5);
        assert_eq!(f.counters["center UV"], u64::from(PROBE_UV));
        Ok(())
    }
    #[test]
    fn graph_binds_the_pages_read_by_both_raster_stages() -> Result<()> {
        for instances in [0, 1, DRAW_PAGE_CHUNKS + 1] {
            let (g, [first, next, table]) = crossing_brick_graph(instances)?;
            let plan = g.compile()?.commands;
            assert!(!plan.graph.addresses.contains_key(&table));
            if instances != 0 {
                for (i, p) in plan
                    .graph
                    .passes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.name == "Rasterize resident voxel bricks")
                {
                    assert!(plan.pass_uses[i].contains(&(first, Access::MeshFragment)));
                    assert!(plan.pass_uses[i].contains(&(next, Access::MeshFragment)));
                    assert!(
                        !p.op
                            .program()
                            .unwrap()
                            .bindings
                            .iter()
                            .any(|(r, _)| *r == table)
                    );
                }
                assert!(
                    plan.graph
                        .passes
                        .iter()
                        .any(|p| p.name == "Rasterize resident voxel bricks")
                );
            }
        }
        Ok(())
    }
}
