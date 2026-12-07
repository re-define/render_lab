//! Keep pass IDs dense for the execution plan; resource handles stay stable for frame products.
use super::*;

impl Graph {
    #[cfg(test)]
    pub(crate) fn compile_frame(self) -> Result<Plan> {
        self.compile_frame_with(None)
    }
    pub(crate) fn compile_frame_with(
        mut self,
        mut compiler: Option<&mut Compiler>,
    ) -> Result<Plan> {
        let started = std::time::Instant::now();
        if let Some((template, frame)) = compiler.as_deref_mut().and_then(|c| c.lookup_frame(&self))
        {
            let mut defined = self.validate_graph_header()?;
            self.validate_template_passes(&template, &mut defined)?;
            if frame.culled_passes != 0 {
                let mut alive = frame.live.iter();
                self.passes.retain_mut(|pass| {
                    for parent in &mut pass.after {
                        *parent = frame.remap[*parent];
                    }
                    *alive.next().unwrap()
                });
                self.subranges.remap_passes(&frame.live, &frame.remap);
            }
            self.index.addresses.retain(|r| {
                let keep = !frame.unused.contains(r);
                if !keep {
                    self.resource_meta[r.0].addresses = None;
                }
                keep
            });
            self.index.cluster_caches.retain(|r| {
                let keep = !frame.unused.contains(r);
                if !keep {
                    self.resource_meta[r.0].cluster_cache = None;
                }
                keep
            });
            let mut plan = Plan {
                template_hit: true,
                template_miss: None,
                queue_limit: usize::MAX,
                graph: self,
                steps: frame.steps.clone(),
                written: frame.written.clone(),
                image_usage: frame.images.clone(),
                pass_uses: frame.pass_uses.clone(),
                unused: frame.unused.clone(),
                culled_passes: frame.culled_passes,
                compile_ms: 0.,
            };
            plan.compile_ms = started.elapsed().as_secs_f64() * 1000.;
            return Ok(plan);
        }

        let mut plan = self.compile_with(compiler.as_deref_mut())?;
        let liveness_started = std::time::Instant::now();
        let graph = &mut plan.graph;
        let mut live = vec![false; graph.passes.len()];
        for step in plan.steps.iter().rev() {
            let i = step.index;
            live[i] |= matches!(
                graph.passes[i].op,
                Op::CopyImportedBuffers { .. }
                    | Op::HostRead(_)
                    | Op::ExportBuffer(_)
                    | Op::Counters { .. }
                    | Op::Present(_)
                    | Op::Dlss(_)
            ) || plan.pass_uses[i].iter().any(|(r, access)| {
                let meta = &graph.resource_meta[r.0];
                access.writes() && (meta.history_key.is_some() || meta.cluster_cache.is_some())
            });
            if live[i] {
                for &parent in &step.parents {
                    live[parent] = true;
                }
            }
        }
        plan.culled_passes = live.iter().filter(|&&alive| !alive).count();
        let mut remap = Vec::new();
        if plan.culled_passes != 0 {
            let mut next = 0;
            remap = live
                .iter()
                .map(|&alive| {
                    let i = next;
                    next += usize::from(alive);
                    i
                })
                .collect();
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
            compile::rebuild_barriers_and_usage(&mut plan);
        }

        let graph = &mut plan.graph;
        let mut used = vec![false; graph.resources.len()];
        for pass in &plan.pass_uses {
            for &(r, _) in pass {
                used[r.0] = true;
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
        for &version in &graph.index.cluster_caches {
            if let Some(cache) = graph.resource_meta[version.0].cluster_cache.as_ref()
                && (used[version.0] || used[cache.output.0])
            {
                for r in [version, cache.output, cache.parameters] {
                    used[r.0] = true;
                }
            }
        }
        for &table in graph.index.addresses.iter().rev() {
            if used[table.0]
                && let Some(refs) = graph.resource_meta[table.0].addresses.as_ref()
            {
                for e in &refs.entries {
                    used[e.resource.0] = true;
                }
            }
        }
        graph.index.addresses.retain(|r| {
            let keep = used[r.0];
            if !keep {
                graph.resource_meta[r.0].addresses = None;
            }
            keep
        });
        graph.index.cluster_caches.retain(|r| {
            let keep = used[r.0];
            if !keep {
                graph.resource_meta[r.0].cluster_cache = None;
            }
            keep
        });
        plan.unused.extend(
            used.iter()
                .enumerate()
                .filter_map(|(i, &v)| (!v).then_some(Resource(i))),
        );
        if let Some(c) = compiler {
            c.remember_frame(schedule_cache::FrameTemplate {
                live,
                remap,
                culled_passes: plan.culled_passes,
                steps: plan.steps.clone(),
                written: plan.written.clone(),
                images: plan.image_usage.clone(),
                pass_uses: plan.pass_uses.clone(),
                unused: plan.unused.clone(),
            });
        }
        plan.compile_ms += liveness_started.elapsed().as_secs_f64() * 1000.;
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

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
                    Op::CopyImportedBuffers {
                        copies: vec![ImportedBufferCopy {
                            src,
                            dst,
                            bytes: 16,
                        }],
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
                Op::CopyImportedBuffers {
                    copies: vec![ImportedBufferCopy {
                        src,
                        dst,
                        bytes: 16,
                    }],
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
        let effect = g.pass("external consumer", Op::ExportBuffer(side));
        g.passes[effect].after.push(setup);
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
    fn culling_dead_image_reader_restores_layout_transition_for_live_reader() -> Result<()> {
        let mut g = Graph::new([4, 4]);
        let img = g.resource(
            "img",
            Storage::Image(ImageDesc::new([4, 4], ImageFormat::Rgba32Float)),
        );
        let dead_out = g.local_buffer("dead out", 64);
        let live_out = g.local_buffer("live out", 64);
        let upload = g.input("src", vec![0; 4 * 4 * 16]);
        g.pass(
            "upload",
            Op::WritePixels {
                buffer: upload,
                image: img,
            },
        );
        // Dead reader runs first and originally owned the CopyDst -> ComputeSample barrier.
        g.pass(
            "dead sample",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![
                        (img, Access::ComputeSample),
                        (dead_out, Access::ComputeWrite),
                    ],
                    push: vec![],
                },
                groups: [1; 3],
            },
        );
        // Live reader runs second and originally inherited the layout with zero barriers.
        let live_sample = g.pass(
            "live sample",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![
                        (img, Access::ComputeSample),
                        (live_out, Access::ComputeWrite),
                    ],
                    push: vec![],
                },
                groups: [1; 3],
            },
        );
        g.pass("export", Op::ExportBuffer(live_out));
        let _ = live_sample;
        let plan = g.compile_frame()?;
        assert_eq!(plan.culled_passes, 1);
        let live_step = plan
            .steps
            .iter()
            .find(|s| plan.graph.passes[s.index].name == "live sample")
            .expect("live sample survived");
        assert!(
            live_step
                .barriers
                .iter()
                .any(|b| b.resource == img && b.to == Access::ComputeSample),
            "live reader must receive CopyDst -> ComputeSample barrier after dead reader is culled"
        );
        Ok(())
    }
}
