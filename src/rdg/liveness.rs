//! Keep pass IDs dense for the execution plan; resource handles stay stable for frame products.
use super::*;

impl Graph {
    /// Keep an operation that changes externally observable state even if no frame output reads it.
    pub fn mark_external_effect(&mut self, pass: usize) -> Result<()> {
        ensure!(pass < self.passes.len(), "unknown external-effect pass");
        self.external_effects.insert(pass);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn compile_frame(self) -> Result<Plan> {
        self.compile_frame_with(None)
    }
    pub(crate) fn compile_frame_with(self, compiler: Option<&mut Compiler>) -> Result<Plan> {
        // Keep the original whole-resource plan available for differential replay.
        if std::env::var_os("RENDER_LAB_REFERENCE_RDG").is_some_and(|v| v == "1") {
            let mut graph = self;
            graph.subranges = Default::default();
            for (_, s) in &graph.resources {
                if let Storage::ImageView { parent, .. } = s {
                    graph.subranges.split.insert(*parent);
                }
            }
            return graph.compile();
        }
        let mut plan = self.compile_with(compiler)?;
        let started = std::time::Instant::now();
        let graph = &mut plan.graph;
        let mut live = vec![false; graph.passes.len()];
        for step in plan.steps.iter().rev() {
            let i = step.index;
            live[i] |= graph.external_effects.contains(&i)
                || matches!(
                    graph.passes[i].op,
                    Op::CopyImportedBuffer { .. }
                        | Op::HostRead(_)
                        | Op::ExportBuffer(_)
                        | Op::Counters { .. }
                        | Op::Present(_)
                        | Op::Dlss(_)
                )
                || plan.pass_uses[i].iter().any(|(r, access)| {
                    let root = graph.root_resource(*r);
                    access.writes()
                        && (graph.histories.contains_key(&root)
                            || graph.cluster_caches.contains_key(&root))
                });
            if live[i] {
                for &parent in &step.parents {
                    live[parent] = true;
                }
            }
        }
        plan.culled_passes = live.iter().filter(|&&alive| !alive).count();
        if plan.culled_passes != 0 {
            let mut next = 0;
            let remap: Vec<_> = live
                .iter()
                .map(|&alive| {
                    let i = next;
                    next += usize::from(alive);
                    i
                })
                .collect();
            graph.external_effects = graph.external_effects.iter().map(|&i| remap[i]).collect();
            let mut alive = live.iter();
            graph.passes.retain_mut(|pass| {
                for parent in &mut pass.after {
                    *parent = remap[*parent];
                }
                *alive.next().unwrap()
            });
            plan.steps.retain_mut(|step| {
                if !live[step.index] {
                    return false;
                }
                step.index = remap[step.index];
                for parent in &mut step.parents {
                    *parent = remap[*parent];
                }
                true
            });
            let mut alive = live.iter();
            plan.pass_uses.retain(|_| *alive.next().unwrap());
            // Range descriptors refer to the construction order; the backend only needs the set of split resources.
            graph.subranges.remap_passes(&live, &remap);
        }

        let mut used = vec![false; graph.resources.len()];
        for pass in &plan.pass_uses {
            for &(r, _) in pass {
                used[r.0] = true;
            }
        }
        for idx in 0..graph.resources.len() {
            if used[idx]
                && let Storage::ImageView { parent, .. } = graph.resources[idx].1
            {
                used[parent.0] = true;
            }
        }
        // The driver consumes topology and device addresses indirectly, even for address-copy passes.
        for pass in &graph.passes {
            if let Op::BuildBlas { ref builds } = pass.op {
                for b in builds {
                    used[b.topology.0] = true;
                }
            }
        }
        for (version, cache) in &graph.cluster_caches {
            if used[version.0] || used[cache.output.0] {
                for r in [*version, cache.output, cache.parameters] {
                    used[r.0] = true;
                }
            }
        }
        for (table, refs) in graph.addresses.iter().rev() {
            if used[table.0] {
                for e in refs {
                    used[e.resource.0] = true;
                }
            }
        }
        graph.addresses.retain(|r, _| used[r.0]);
        graph.cluster_caches.retain(|r, _| used[r.0]);
        plan.unused.extend(
            used.iter()
                .enumerate()
                .filter_map(|(i, &v)| (!v).then_some(Resource(i))),
        );
        plan.compile_ms += started.elapsed().as_secs_f64() * 1000.;
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute(graph: &mut Graph, label: &str, resource: Resource, access: Access) -> usize {
        graph.pass(
            label,
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![(resource, access)],
                    push: vec![],
                },
                groups: [1; 3],
            },
        )
    }

    #[test]
    fn imported_copy_must_match_once_even_if_no_output_reads_it() {
        for (count, wrong_destination) in [(0, false), (1, true), (2, false), (1, false)] {
            let mut g = Graph::new([1, 1]);
            let dst = g.imported_buffer("external", 64);
            let src = g.upload_source(dst, 16);
            let dst = if wrong_destination {
                g.imported_buffer("other", 64)
            } else {
                dst
            };
            for _ in 0..count {
                g.pass(
                    "external copy",
                    Op::CopyImportedBuffer {
                        src,
                        dst,
                        bytes: 16,
                    },
                );
            }
            let plan = g.compile_frame();
            if count == 1 && !wrong_destination {
                assert_eq!(plan.unwrap().graph().passes.len(), 1);
            } else {
                assert!(plan.is_err());
            }
        }
        let mut g = Graph::new([1, 1]);
        let dst = g.imported_buffer("external", 64);
        for _ in 0..2 {
            let src = g.upload_source(dst, 16);
            g.pass(
                "duplicate initialization",
                Op::CopyImportedBuffer {
                    src,
                    dst,
                    bytes: 16,
                },
            );
        }
        assert!(g.compile_frame().is_err());
    }

    #[test]
    fn exporting_a_buffer_keeps_its_writer_without_a_host_read() -> Result<()> {
        let mut g = Graph::new([1, 1]);
        let out = g.input("out", vec![0; 4]);
        let dead = g.input("dead", vec![0; 4]);
        compute(&mut g, "discard me", dead, Access::ComputeWrite);
        compute(&mut g, "final color", out, Access::ComputeWrite);
        g.pass("export", Op::ExportBuffer(out));
        let plan = g.compile_frame()?;
        assert_eq!(plan.culled_passes, 1);
        assert_eq!(plan.graph.passes[0].name, "final color");
        assert!(matches!(plan.graph.passes[1].op, Op::ExportBuffer(r) if r == out));
        assert_eq!(plan.steps[1].parents, [0]);
        Ok(())
    }

    #[test]
    fn frame_keeps_effects_history_and_explicit_parents_and_skips_dead_storage() -> Result<()> {
        let mut g = Graph::new([1, 1]);
        let dead = g.input("unused", vec![0; 16]);
        let out = g.input("out", vec![0; 4]);
        let history = g.history_buffer("next frame", 7, 16);
        let side = g.input("side effect", vec![0; 4]);
        compute(&mut g, "unused pass", dead, Access::ComputeWrite);
        let setup = compute(&mut g, "external setup", side, Access::ComputeRead);
        let effect = compute(&mut g, "external consumer", side, Access::ComputeRead);
        g.passes[effect].after.push(setup);
        g.mark_external_effect(effect)?;
        compute(&mut g, "persistent producer", history, Access::ComputeWrite);
        g.pass("export", Op::HostRead(out));
        let p = g.compile_frame()?;
        assert_eq!(p.culled_passes, 1);
        assert_eq!(p.unused, BTreeSet::from([dead]));
        assert_eq!(p.graph.passes[1].after, [0]);
        assert!(
            p.steps
                .iter()
                .find(|s| s.index == 1)
                .unwrap()
                .parents
                .contains(&0)
        );
        Ok(())
    }

    #[test]
    fn separate_ranges_run_independently_and_full_reader_joins_writers() -> Result<()> {
        let mut g = Graph::new([1, 1]);
        let r = g.resource(
            "mips",
            Storage::Buffer {
                bytes: 16,
                initial: None,
            },
        );
        let a = compute(&mut g, "first", r, Access::ComputeWrite);
        let b = compute(&mut g, "second", r, Access::ComputeWrite);
        assert!(
            g.buffer_ranges(a, r, vec![(0..17, Access::ComputeWrite)])
                .is_err()
        );
        assert!(
            g.buffer_ranges(
                a,
                r,
                vec![(0..9, Access::ComputeWrite), (8..10, Access::ComputeWrite)]
            )
            .is_err()
        );
        g.buffer_ranges(a, r, vec![(0..8, Access::ComputeWrite)])?;
        g.buffer_ranges(b, r, vec![(8..16, Access::ComputeWrite)])?;
        let c = compute(&mut g, "mix", r, Access::ComputeReadWrite);
        g.buffer_ranges(
            c,
            r,
            vec![(0..4, Access::ComputeRead), (4..8, Access::ComputeWrite)],
        )?;
        let out = g.pass("export", Op::HostRead(r));
        let plan = g.compile_frame()?;
        let parents = |i| &plan.steps.iter().find(|s| s.index == i).unwrap().parents;
        assert!(parents(a).is_empty() && parents(b).is_empty());
        assert_eq!(parents(c), &[a]);
        assert!(parents(out).contains(&b) && parents(out).contains(&c));
        Ok(())
    }

    #[test]
    fn unwritten_interval_is_rejected_even_if_another_interval_is_defined() -> Result<()> {
        let mut g = Graph::new([1, 1]);
        let r = g.resource(
            "partial",
            Storage::Buffer {
                bytes: 16,
                initial: None,
            },
        );
        let write = compute(&mut g, "low only", r, Access::ComputeWrite);
        g.buffer_ranges(write, r, vec![(0..8, Access::ComputeWrite)])?;
        g.pass("all", Op::HostRead(r));
        assert!(
            g.compile_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("uninitialized")
        );
        Ok(())
    }

    #[test]
    fn image_views_track_mips_and_layers_independently_and_coalesce_barriers() -> Result<()> {
        let mut g = Graph::new([64, 64]);
        let pyramid = g.resource(
            "pyramid",
            Storage::Image(ImageDesc::new([64, 64], ImageFormat::Rgba32Float).with_mips(3)),
        );
        let mip0_store = g.image_view("mip0 write", pyramid, ImageRange::mip(0))?;
        let mip0_sample = g.image_view("mip0 sample", pyramid, ImageRange::mip(0))?;
        let mip1_store = g.image_view("mip1 write", pyramid, ImageRange::mip(1))?;
        let mip2_store = g.image_view("mip2 write", pyramid, ImageRange::mip(2))?;
        let unused_view = g.image_view("unused mip2", pyramid, ImageRange::mip(2))?;

        let seed = compute(&mut g, "seed mip0", mip0_store, Access::ImageWrite);
        // Mip 1 downsamples from mip 0 while mip 2 is independently cleared in parallel!
        let down = g.pass(
            "downsample mip0 -> mip1",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![
                        (mip0_sample, Access::ComputeSample),
                        (mip1_store, Access::ImageWrite),
                    ],
                    push: vec![],
                },
                groups: [4, 4, 1],
            },
        );
        let clear_mip2 = compute(&mut g, "clear mip2", mip2_store, Access::ImageWrite);
        let out = g.input("out", vec![0; 16]);
        let final_sample = g.pass(
            "sample full pyramid",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![
                        (pyramid, Access::ComputeSample),
                        (out, Access::ComputeWrite),
                    ],
                    push: vec![],
                },
                groups: [1, 1, 1],
            },
        );
        g.pass("export", Op::HostRead(out));

        let plan = g.compile_frame()?;
        assert!(plan.unused.contains(&unused_view));
        assert!(!plan.unused.contains(&pyramid));
        let step_of = |i| plan.steps.iter().find(|s| s.index == i).unwrap();
        // clear_mip2 has no dependency on seed or down!
        assert!(step_of(clear_mip2).parents.is_empty());
        assert_eq!(step_of(down).parents, vec![seed]);
        assert!(
            step_of(final_sample).parents.contains(&down)
                && step_of(final_sample).parents.contains(&clear_mip2)
        );
        // In final_sample: mip0 was already in ComputeSample (no transition needed), while
        // mip1 and mip2 were both in ImageWrite and coalesce into one [mip 1..3] barrier!
        let final_barriers = &step_of(final_sample).barriers;
        assert_eq!(final_barriers.len(), 1);
        assert_eq!(
            final_barriers[0].range,
            Some(ImageRange {
                base_mip: 1,
                mip_count: 2,
                base_layer: 0,
                layer_count: 1,
            })
        );
        assert_eq!(final_barriers[0].from, vec![Access::ImageWrite]);
        assert_eq!(final_barriers[0].to, Access::ComputeSample);

        // Reading full pyramid when mip2 was never written must fail uninitialized check.
        let mut incomplete = Graph::new([32, 32]);
        let img = incomplete.resource(
            "incomplete",
            Storage::Image(ImageDesc::new([32, 32], ImageFormat::Rgba8).with_mips(2)),
        );
        let m0 = incomplete.image_view("m0", img, ImageRange::mip(0))?;
        compute(&mut incomplete, "write m0 only", m0, Access::ImageWrite);
        compute(&mut incomplete, "sample all", img, Access::ComputeSample);
        assert!(
            incomplete
                .compile()
                .err()
                .unwrap()
                .to_string()
                .contains("uninitialized")
        );
        Ok(())
    }
}
