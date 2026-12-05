//! One dispatch poses many instances of a mesh into two scene-wide pooled RDG buffers
//! (current-frame vertices and previous-frame positions), sliced by `(vertex_offset, vertex_count)`.
use super::*;
use crate::rdg::Graph;
use anyhow::Context;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SkinSlice {
    pub buffer: Resource,
    pub vertex_offset: u32,
    pub vertex_count: u32,
}

impl SkinSlice {
    pub const fn address(self, stride: u64) -> AddressEntry {
        AddressEntry::new(self.buffer, self.vertex_offset as u64 * stride)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Page(usize),
    Gpu(Resource),
}

#[derive(Clone, Copy)]
struct PaletteSlot {
    source: Source,
    offset: u32,
    stride: u32,
}

#[derive(Default)]
pub(in crate::render) struct SkinBatches {
    active: BTreeMap<(Resource, bool, Source), usize>,
    // Hold each palette until the graph is finalized so its Arc address cannot be recycled.
    palettes: BTreeMap<usize, (Arc<[Mat4]>, PaletteSlot)>,
    pages: Vec<Vec<[f32; 4]>>,
    batches: Vec<Batch>,
    current_pool: Option<Resource>,
    current_vertices: u32,
    previous_pool: Option<Resource>,
    previous_vertices: u32,
}

struct Batch {
    pass: usize,
    page: Source,
    previous: bool,
    first_in_pool: bool,
    vertex_count: u32,
    jobs: Vec<SkinJob>,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct SkinJob {
    model: [f32; 16],
    root: [f32; 16],
    // offset.x = matrix palette offset, offset.y = pooled destination vertex offset.
    offset: [u32; 4],
}

impl SkinBatches {
    fn palette_slot(&mut self, palette: &Arc<[Mat4]>) -> Result<PaletteSlot> {
        let key = palette.as_ptr() as usize;
        if let Some((_, slot)) = self.palettes.get(&key) {
            return Ok(*slot);
        }
        let affine = palette.iter().all(|m| m.row(3) == glam::Vec4::W);
        let stride = if affine { 3 } else { 4 };
        const MAX_ROWS: usize = (16 << 20) / size_of::<[f32; 4]>();
        if self
            .pages
            .last()
            .is_none_or(|p| p.len() + palette.len() * stride > MAX_ROWS)
        {
            self.pages.push(Vec::new());
        }
        let page = self.pages.len() - 1;
        let offset = self.pages[page].len().try_into()?;
        for matrix in palette.iter() {
            if affine {
                self.pages[page].extend((0..3).map(|row| matrix.row(row).to_array()));
            } else {
                self.pages[page].extend(matrix.to_cols_array_2d());
            }
        }
        let slot = PaletteSlot {
            source: Source::Page(page),
            offset,
            stride: stride as u32,
        };
        self.palettes.insert(key, (palette.clone(), slot));
        Ok(slot)
    }
    pub(super) fn add(
        &mut self,
        g: &mut Graph,
        input: MeshInputs,
        vertices: u32,
        [model, root]: [Mat4; 2],
        palette: &Arc<[Mat4]>,
        previous: bool,
    ) -> Result<SkinSlice> {
        let slot = self.palette_slot(palette)?;
        self.add_source(g, input, vertices, [model, root], slot, previous)
    }

    pub(super) fn add_gpu(
        &mut self,
        g: &mut Graph,
        input: MeshInputs,
        vertices: u32,
        transforms: [Mat4; 2],
        pose: Resource,
        previous: bool,
    ) -> Result<SkinSlice> {
        self.add_source(
            g,
            input,
            vertices,
            transforms,
            PaletteSlot {
                source: Source::Gpu(pose),
                offset: 0,
                stride: 4,
            },
            previous,
        )
    }

    fn add_source(
        &mut self,
        g: &mut Graph,
        input: MeshInputs,
        vertices: u32,
        [model, root]: [Mat4; 2],
        PaletteSlot {
            source: page,
            offset,
            stride,
        }: PaletteSlot,
        previous: bool,
    ) -> Result<SkinSlice> {
        let influences = input
            .influences
            .context("skinned mesh lacks joint influences")?;
        let (pool, vertex_offset, first_pool_alloc) = if previous {
            let first = self.previous_pool.is_none();
            let pool = *self
                .previous_pool
                .get_or_insert_with(|| g.local_buffer("Previous GPU-skinned positions", 16));
            let start = self.previous_vertices;
            self.previous_vertices = self
                .previous_vertices
                .checked_add(vertices)
                .context("previous skinned vertex pool overflow")?;
            (pool, start, first)
        } else {
            let first = self.current_pool.is_none();
            let pool = *self
                .current_pool
                .get_or_insert_with(|| g.local_buffer("GPU-skinned vertices", 16));
            let start = self.current_vertices;
            self.current_vertices = self
                .current_vertices
                .checked_add(vertices)
                .context("skinned vertex pool overflow")?;
            (pool, start, first)
        };
        let key = (input.vertices, previous, page);
        let max_instances = 65_535;
        let index = match self.active.get(&key).copied() {
            Some(i) if self.batches[i].jobs.len() < max_instances => i,
            _ => {
                // Reserve the producer at the first use, before any consumer is registered.
                let groups = vertices.div_ceil(64);
                let pass = g.pass_in(
                    PassPhase::Animation,
                    if previous {
                        "GPU skin previous positions"
                    } else {
                        "GPU skin mesh"
                    },
                    Op::Compute {
                        program: Dispatch {
                            shader: Shader::Compute(if previous {
                                include_bytes!(concat!(env!("OUT_DIR"), "/skin_previous.comp.spv"))
                            } else {
                                include_bytes!(concat!(env!("OUT_DIR"), "/skin.comp.spv"))
                            }),
                            bindings: vec![
                                (input.vertices, Access::ComputeRead),
                                (influences, Access::ComputeRead),
                            ],
                            push: bytemuck::bytes_of(&vertices).to_vec(),
                        },
                        groups: [groups.min(32768), groups.div_ceil(32768), 0],
                    },
                );
                let i = self.batches.len();
                self.batches.push(Batch {
                    pass,
                    page,
                    previous,
                    first_in_pool: first_pool_alloc,
                    vertex_count: vertices,
                    jobs: Vec::new(),
                });
                self.active.insert(key, i);
                i
            }
        };
        let batch = &mut self.batches[index];
        batch.jobs.push(SkinJob {
            model: model.to_cols_array(),
            root: root.to_cols_array(),
            offset: [offset, vertex_offset, stride, 0],
        });
        Ok(SkinSlice {
            buffer: pool,
            vertex_offset,
            vertex_count: vertices,
        })
    }

    pub(in crate::render) fn finish(self, g: &mut Graph) -> Vec<Resource> {
        if let Some(pool) = self.current_pool {
            g.grow_local_buffer(pool, (self.current_vertices as usize * 32).max(16));
        }
        if let Some(pool) = self.previous_pool {
            g.grow_local_buffer(pool, (self.previous_vertices as usize * 16).max(16));
        }
        let pages: Vec<_> = self
            .pages
            .into_iter()
            .map(|records| g.table("Skin pose matrices", &crate::rdg::rows::Rows::new(&records)))
            .collect();
        let current_batches = self.batches.iter().filter(|b| !b.previous).count();
        let previous_batches = self.batches.iter().filter(|b| b.previous).count();
        let split_current = self.current_vertices > 0
            && current_batches > 1
            && self
                .batches
                .iter()
                .filter(|b| !b.previous)
                .all(|b| b.vertex_count > 0);
        let split_previous = self.previous_vertices > 0
            && previous_batches > 1
            && self
                .batches
                .iter()
                .filter(|b| b.previous)
                .all(|b| b.vertex_count > 0);
        for batch in self.batches {
            let instances = batch.jobs.len() as u32;
            let jobs = g.input(
                "Skin part transforms and palette offsets",
                bytemuck::cast_slice(&batch.jobs).to_vec(),
            );
            let (pool, split, stride) = if batch.previous {
                (self.previous_pool.unwrap(), split_previous, 16usize)
            } else {
                (self.current_pool.unwrap(), split_current, 32usize)
            };
            let access = if split || batch.first_in_pool {
                Access::ComputeWrite
            } else {
                Access::ComputeReadWrite
            };
            let Op::Compute { program, groups } = &mut g.passes[batch.pass].op else {
                unreachable!()
            };
            groups[2] = instances;
            program.bindings.extend([
                (
                    match batch.page {
                        Source::Page(i) => pages[i],
                        Source::Gpu(r) => r,
                    },
                    Access::ComputeRead,
                ),
                (pool, access),
                (jobs, Access::ComputeRead),
            ]);
            if split {
                let mut ranges: Vec<(std::ops::Range<usize>, Access)> = Vec::new();
                for job in &batch.jobs {
                    let start = job.offset[1] as usize * stride;
                    let end = (job.offset[1] + batch.vertex_count) as usize * stride;
                    if let Some((prev, _)) = ranges.last_mut()
                        && prev.end == start
                    {
                        prev.end = end;
                    } else {
                        ranges.push((start..end, Access::ComputeWrite));
                    }
                }
                g.buffer_ranges(batch.pass, pool, ranges)
                    .expect("disjoint skinning pool byte ranges");
            }
        }
        pages
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two vertices per part exercise both the weighted joint transform and zero-weight
    // fallback. Reuse the asset for two actors with entirely different poses and history.
    fn two_actors(root_shift: f32) -> Result<(FramePlan, Vec<f32>)> {
        let mut g = FrameGraph::new([48, 1]);
        let vertices: [[f32; 8]; 2] = [[1., 0., 0., 0.25, 0., 1., 0., 0.75]; 2];
        let joints = [[0, 0, 0, 0, 1_f32.to_bits(), 0, 0, 0], [0; 8]];
        let mesh = MeshInputs {
            vertices: g.input("mesh", bytemuck::cast_slice(&vertices).to_vec()),
            faces: g.input("faces", vec![0; 16]),
            influences: Some(g.input("influences", bytemuck::cast_slice(&joints).to_vec())),
            last_joint: Some(0),
        };
        let readback = g.input("result", vec![0; 48 * 4]);
        let mut expected_current = Vec::new();
        let mut expected_previous = Vec::new();
        let mut current_pool = None;
        let mut previous_pool = None;
        for (actor_idx, actor) in [0., 100.].into_iter().enumerate() {
            for previous in [false, true] {
                let dx = root_shift + actor + if previous { 10. } else { 20. };
                let translate = |x| Mat4::from_translation(Vec3::new(x, 0., 0.));
                let slice = g.geometry.skins.add(
                    &mut g.graph,
                    mesh,
                    2,
                    [translate(dx + 2.), translate(dx - 3.)],
                    &Arc::from([translate(3.)]),
                    previous,
                )?;
                assert_eq!(slice.vertex_offset, (actor_idx as u32) * 2);
                assert_eq!(slice.vertex_count, 2);
                for position in [dx + 1., dx + 3.] {
                    if previous {
                        previous_pool = Some(slice.buffer);
                        expected_previous.extend([position, 0., 0., 1.]);
                    } else {
                        current_pool = Some(slice.buffer);
                        expected_current.extend([position, 0., 0., 0.25, 0., 1., 0., 0.75]);
                    }
                }
            }
        }
        let cur_words = expected_current.len() as u32;
        let prev_words = expected_previous.len() as u32;
        for (pool, base, words) in [
            (current_pool.unwrap(), 0u32, cur_words),
            (previous_pool.unwrap(), cur_words, prev_words),
        ] {
            g.pass(
                "Copy posed vertices",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(include_bytes!(concat!(
                            env!("OUT_DIR"),
                            "/surface_tail.comp.spv"
                        ))),
                        bindings: vec![
                            (pool, Access::ComputeRead),
                            (readback, Access::ComputeReadWrite),
                        ],
                        push: bytemuck::bytes_of(&[base, words]).to_vec(),
                    },
                    groups: [1; 3],
                },
            );
        }
        let mut expected = expected_current;
        expected.extend(expected_previous);
        g.set_output(readback);
        Ok((g.compile()?, expected))
    }

    #[test]
    fn shared_skin_with_different_part_transforms_uploads_one_palette() -> Result<()> {
        let mut skins = SkinBatches::default();
        let p: Arc<[Mat4]> = Arc::from([Mat4::IDENTITY, Mat4::from_scale(Vec3::splat(2.))]);
        let mut g = Graph::new([1, 1]);
        let mut pools = Vec::new();
        for mesh in 0..2 {
            let inputs = MeshInputs {
                vertices: g.input("vertices", vec![0; 32]),
                faces: g.input("faces", vec![0; 16]),
                influences: Some(g.input("weights", vec![0; 32])),
                last_joint: Some(1),
            };
            let slice = skins.add(
                &mut g,
                inputs,
                1,
                [
                    Mat4::from_translation(Vec3::X * mesh as f32),
                    Mat4::IDENTITY,
                ],
                &p,
                false,
            )?;
            assert_eq!(slice.vertex_offset, mesh as u32);
            pools.push(slice.buffer);
        }
        assert_eq!(pools[0], pools[1]);
        assert_eq!(skins.pages.len(), 1);
        assert_eq!(skins.pages[0].len(), 6);
        assert_eq!(skins.batches.len(), 2);
        assert_eq!(
            skins.batches[0].jobs[0].offset[0],
            skins.batches[1].jobs[0].offset[0]
        );
        assert_eq!(skins.batches[0].jobs[0].offset[1], 0);
        assert_eq!(skins.batches[1].jobs[0].offset[1], 1);
        assert_ne!(
            skins.batches[0].jobs[0].model,
            skins.batches[1].jobs[0].model
        );
        Ok(())
    }
    #[test]
    fn two_actors_share_dispatches_and_declare_only_two_pooled_buffers() -> Result<()> {
        let (plan, _) = two_actors(0.)?;
        let skin_pools: Vec<_> = plan
            .graph
            .resources
            .iter()
            .filter(|(n, _)| n == "GPU-skinned vertices" || n == "Previous GPU-skinned positions")
            .collect();
        assert_eq!(skin_pools.len(), 2);
        let producers: Vec<_> = plan
            .graph
            .passes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.phase == PassPhase::Animation)
            .collect();
        assert_eq!(producers.len(), 2);
        for (producer, pass) in producers {
            assert!(matches!(
                pass.op,
                Op::Compute {
                    groups: [1, 1, 2],
                    ..
                }
            ));
            let writes: Vec<_> = plan.pass_uses[producer]
                .iter()
                .filter(|(_, a)| *a == Access::ComputeWrite)
                .collect();
            assert_eq!(writes.len(), 1);
            for &(out, _) in writes {
                let consumer = plan
                    .steps
                    .iter()
                    .find(|step| plan.pass_uses[step.index].contains(&(out, Access::ComputeRead)))
                    .unwrap();
                assert!(consumer.parents.contains(&producer));
            }
        }
        Ok(())
    }

    #[test]
    fn distinct_skinned_meshes_execute_in_parallel_via_buffer_ranges() -> Result<()> {
        let mut g = FrameGraph::new([4, 1]);
        let vertices: [[f32; 8]; 2] = [[1., 0., 0., 0.25, 0., 1., 0., 0.75]; 2];
        let joints = [[0, 0, 0, 0, 1_f32.to_bits(), 0, 0, 0], [0; 8]];
        let mesh_a = MeshInputs {
            vertices: g.input("mesh_a", bytemuck::cast_slice(&vertices).to_vec()),
            faces: g.input("faces_a", vec![0; 16]),
            influences: Some(g.input("inf_a", bytemuck::cast_slice(&joints).to_vec())),
            last_joint: Some(0),
        };
        let mesh_b = MeshInputs {
            vertices: g.input("mesh_b", bytemuck::cast_slice(&vertices).to_vec()),
            faces: g.input("faces_b", vec![0; 16]),
            influences: Some(g.input("inf_b", bytemuck::cast_slice(&joints).to_vec())),
            last_joint: Some(0),
        };
        let palette = Arc::from([Mat4::IDENTITY]);
        let slice_a = g.geometry.skins.add(
            &mut g.graph,
            mesh_a,
            2,
            [Mat4::IDENTITY; 2],
            &palette,
            false,
        )?;
        let slice_b = g.geometry.skins.add(
            &mut g.graph,
            mesh_b,
            2,
            [Mat4::IDENTITY; 2],
            &palette,
            false,
        )?;
        assert_eq!(slice_a.buffer, slice_b.buffer);
        assert_eq!(slice_a.vertex_offset, 0);
        assert_eq!(slice_b.vertex_offset, 2);
        let readback = g.input("out", vec![0; 48 * 4]);
        g.pass(
            "consume skinned pool",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(include_bytes!(concat!(
                        env!("OUT_DIR"),
                        "/surface_tail.comp.spv"
                    ))),
                    bindings: vec![
                        (slice_a.buffer, Access::ComputeRead),
                        (readback, Access::ComputeReadWrite),
                    ],
                    push: bytemuck::bytes_of(&[0u32, 32u32]).to_vec(),
                },
                groups: [1; 3],
            },
        );
        g.set_output(readback);
        let plan = g.compile()?;
        let anim_steps: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| plan.graph.passes[s.index].phase == PassPhase::Animation)
            .collect();
        assert_eq!(anim_steps.len(), 2);
        assert!(
            anim_steps[0].parents.is_empty() && anim_steps[1].parents.is_empty(),
            "disjoint skin batches must not serialize against each other"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and descriptor heaps"]
    fn batched_gpu_skin_matches_both_actors_and_their_previous_poses() -> Result<()> {
        let mut backend = crate::rhi::Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        for tick in 0..4 {
            let (plan, expected) = two_actors(tick as f32 * 3.)?;
            let frame = backend.execute(plan, &pool)?;
            let actual: Vec<f32> = frame
                .pixels
                .chunks_exact(4)
                .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
                .collect();
            assert_eq!(actual, expected);
            if tick == 0 {
                assert_eq!(frame.profile.skin_pose_upload_bytes, 4 * 48);
            }
            if tick >= 2 {
                assert_eq!(frame.profile.skin_pose_upload_bytes, 0);
            }
        }
        Ok(())
    }
}
