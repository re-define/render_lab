//! Reuse capacity-compatible temporary buffers and transient image arenas across proven queue lifetimes.
use super::{device::ImageAliasReq, queues::physical_queue, *};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageAlias {
    pub arena: usize,
    pub offset: u64,
}

#[derive(Clone, Debug)]
pub(super) struct ArenaPlan {
    pub memory_type: u32,
    pub size: u64,
    pub leader_name: String,
}

#[derive(Default)]
pub(super) struct Reuse {
    pub groups: BTreeMap<Resource, Resource>,
    pub image_arenas: Vec<ArenaPlan>,
    pub image_aliases: BTreeMap<Resource, ImageAlias>,
    pub saved_bytes: u64,
}

#[derive(Default)]
struct Interval {
    first: Option<(usize, Access)>,
    // One-based order in the compiled command sequence, zero means unused on that queue.
    last: [usize; 3],
    accesses: Vec<Access>,
}

struct ImageOccupant {
    resource: Resource,
    range: Range<u64>,
    last: [usize; 3],
    accesses: Vec<Access>,
}

struct WorkingArena {
    memory_type: u32,
    size: u64,
    leader_name: String,
    occupants: Vec<ImageOccupant>,
}

impl WorkingArena {
    fn best_offset(&self, req: ImageAliasReq, seen: [usize; 3]) -> Option<(u64, u64)> {
        let mut live_ranges = Vec::new();
        let mut has_finished = false;
        for occ in &self.occupants {
            if occ
                .last
                .iter()
                .zip(seen)
                .all(|(&end, frontier)| end <= frontier)
            {
                has_finished = true;
            } else {
                live_ranges.push(occ.range.clone());
            }
        }
        if !has_finished {
            return None;
        }
        live_ranges.sort_by_key(|r| r.start);
        let mut candidates = Vec::with_capacity(live_ranges.len() + 1);
        candidates.push(0u64);
        for r in &live_ranges {
            if let Some(aligned) = r.end.checked_next_multiple_of(req.alignment) {
                candidates.push(aligned);
            }
        }
        let mut best: Option<(u64, u64)> = None;
        for offset in candidates {
            let Some(end) = offset.checked_add(req.size) else {
                continue;
            };
            if offset >= self.size {
                continue;
            }
            if end > self.size.saturating_mul(2).max(req.size) {
                continue;
            }
            if live_ranges
                .iter()
                .any(|live| live.start < end && offset < live.end)
            {
                continue;
            }
            let next_size = self.size.max(end);
            let saved = (self.size + req.size).saturating_sub(next_size);
            if saved == 0 {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, best_saved)) => saved > best_saved,
            };
            if replace {
                best = Some((offset, saved));
            }
        }
        best
    }
}

impl Reuse {
    #[cfg(test)]
    pub fn plan(plan: &mut FramePlan, queues: usize) -> Self {
        Self::plan_with(plan, queues, true, |_, _| None)
    }

    pub fn plan_with(
        plan: &mut FramePlan,
        queues: usize,
        retain_capacity: bool,
        mut image_req: impl FnMut(ImageDesc, ImageUsage) -> Option<ImageAliasReq>,
    ) -> Self {
        let output = plan.output;
        let plan = &mut plan.commands;
        let mut intervals: Vec<_> = (0..plan.graph.resources.len())
            .map(|_| Interval::default())
            .collect();
        let mut forbidden = BTreeSet::from([output]);
        forbidden.extend(plan.graph.addresses.values().flatten().map(|e| e.resource));
        forbidden.extend(plan.graph.histories.keys().copied());
        forbidden.extend(plan.graph.scratch_owners.keys().copied());
        forbidden.extend(plan.graph.cluster_caches.keys().copied());
        for pass in &plan.graph.passes {
            if let Op::UploadAtlas { image, .. } = pass.op {
                forbidden.insert(plan.graph.root_resource(image));
            }
        }
        let mut buffer_forbidden = forbidden.clone();
        if retain_capacity {
            buffer_forbidden.extend(plan.graph.retained_capacity.keys());
        }
        let mut queue_clocks = [[0usize; 3]; 3];
        let mut clocks = vec![[0usize; 3]; plan.steps.len()];
        for (rank, step) in plan.steps.iter().enumerate() {
            let q = physical_queue(plan.graph.passes[step.index].queue, queues);
            let mut seen = queue_clocks[q];
            for &parent in &step.parents {
                for (value, parent) in seen.iter_mut().zip(clocks[parent]) {
                    *value = (*value).max(parent);
                }
            }
            seen[q] = rank + 1;
            queue_clocks[q] = seen;
            clocks[step.index] = seen;
            for &(raw_r, access) in &plan.pass_uses[step.index] {
                let r = plan.graph.root_resource(raw_r);
                if matches!(plan.graph.resources[r.0].1, Storage::Buffer { .. })
                    && !matches!(
                        access,
                        Access::ComputeWrite
                            | Access::ComputeWriteThenRead
                            | Access::ComputeRead
                            | Access::ComputeReadWrite
                            | Access::Mesh
                            | Access::MeshFragment
                            | Access::Indirect
                            | Access::Fragment
                            | Access::CopySrc
                            | Access::CopyDst
                            | Access::RayRead
                            | Access::RayWrite
                            | Access::RayReadWrite
                    )
                {
                    buffer_forbidden.insert(r);
                }
                let interval = &mut intervals[r.0];
                interval.first.get_or_insert((rank, access));
                interval.last[q] = rank + 1;
                if !interval.accesses.contains(&access) {
                    interval.accesses.push(access);
                }
            }
        }
        let mut starts = Vec::new();
        for (index, (_, storage)) in plan.graph.resources.iter().enumerate() {
            let r = Resource(index);
            if let Storage::Buffer {
                bytes,
                initial: None,
            } = storage
                && let Some((
                    start,
                    access @ (Access::ComputeWrite
                    | Access::ComputeWriteThenRead
                    | Access::CopyDst
                    | Access::RayWrite),
                )) = intervals[index].first
                && !buffer_forbidden.contains(&r)
            {
                starts.push((start, r, *bytes, access));
            }
        }
        starts.sort_by_key(|&(rank, r, ..)| (rank, r));
        let mut pools: [BTreeMap<usize, Vec<Vec<Resource>>>; 2] = Default::default();
        let mut result = Self::default();
        for (start, r, bytes, first_access) in starts {
            let index = plan.steps[start].index;
            let q = physical_queue(plan.graph.passes[index].queue, queues);
            let pool = &mut pools[usize::from(plan.graph.local_buffers.contains(&r))];
            let mut seen = clocks[index];
            seen[q] = start; // Resources touched by one pass overlap.
            // Best fit. Limit the search to the next size octave to preserve larger allocations.
            let Some(chain) = pool
                .range_mut(bytes..=bytes.saturating_mul(2))
                .flat_map(|(_, chains)| chains)
                .find(|chain| {
                    intervals[chain.last().unwrap().0]
                        .last
                        .iter()
                        .zip(seen)
                        .all(|(&end, frontier)| end <= frontier)
                })
            else {
                pool.entry(bytes).or_default().push(vec![r]);
                continue;
            };
            let previous = &intervals[chain.last().unwrap().0];
            for (src, &end) in previous.last.iter().enumerate() {
                if end == 0 || src == q {
                    continue;
                }
                let parent = plan.steps[end - 1].index;
                // Reuse only already-ordered work. Widen the semaphore wait to cover the new binding.
                if !plan.steps[start].parents.contains(&parent) {
                    plan.steps[start].parents.push(parent);
                }
                if !plan.graph.passes[index].after.contains(&parent) {
                    plan.graph.passes[index].after.push(parent);
                }
            }
            plan.steps[start].barriers.push(Barrier {
                resource: r,
                from: previous.accesses.clone(),
                to: first_access,
                range: None,
                discard: false,
            });
            result.saved_bytes += bytes as u64;
            chain.push(r);
        }
        for chain in pools
            .into_iter()
            .flat_map(BTreeMap::into_values)
            .flatten()
            .filter(|c| c.len() > 1)
        {
            let leader = chain[0]; // First user supplies the maximum physical capacity.
            result.groups.extend(chain.into_iter().map(|r| (r, leader)));
        }

        // Pack non-overlapping transient root images into shared device-local ImageArenas.
        let mut image_starts = Vec::new();
        for (index, (_, storage)) in plan.graph.resources.iter().enumerate() {
            let r = Resource(index);
            let Some(desc) = storage.image(plan.graph.extent) else {
                continue;
            };
            if forbidden.contains(&r) || plan.unused.contains(&r) || plan.graph.split_image(r) {
                continue;
            }
            let Some((
                start,
                first_access @ (Access::ColorClear
                | Access::DepthClear
                | Access::CopyDst
                | Access::SdkImageWrite
                | Access::ImageWrite),
            )) = intervals[index].first
            else {
                continue;
            };
            let Some(req) = image_req(desc, plan.image_usage[index]) else {
                continue;
            };
            image_starts.push((start, r, req, first_access));
        }
        image_starts.sort_by_key(|&(rank, r, ..)| (rank, r));
        let mut arenas: Vec<WorkingArena> = Vec::new();
        for (start, r, req, first_access) in image_starts {
            let step_index = plan.steps[start].index;
            let q = physical_queue(plan.graph.passes[step_index].queue, queues);
            let mut seen = clocks[step_index];
            seen[q] = start;
            let best = arenas
                .iter()
                .enumerate()
                .filter(|(_, a)| a.memory_type == req.memory_type)
                .filter_map(|(idx, a)| {
                    let (offset, saved) = a.best_offset(req, seen)?;
                    Some((idx, offset, saved, a.size.max(offset + req.size)))
                })
                .max_by_key(|&(_, _, saved, next_size)| (saved, std::cmp::Reverse(next_size)));
            let Some((arena_idx, offset, saved, next_size)) = best else {
                arenas.push(WorkingArena {
                    memory_type: req.memory_type,
                    size: req.size,
                    leader_name: plan.graph.resources[r.0].0.clone(),
                    occupants: vec![ImageOccupant {
                        resource: r,
                        range: 0..req.size,
                        last: intervals[r.0].last,
                        accesses: intervals[r.0].accesses.clone(),
                    }],
                });
                continue;
            };
            let range = offset..offset + req.size;
            let mut aliasing_from = Vec::new();
            let arena = &mut arenas[arena_idx];
            for prior in &arena.occupants {
                if prior.range.start < range.end && range.start < prior.range.end {
                    for (src, &end) in prior.last.iter().enumerate() {
                        if end == 0 || src == q {
                            continue;
                        }
                        let parent = plan.steps[end - 1].index;
                        if !plan.steps[start].parents.contains(&parent) {
                            plan.steps[start].parents.push(parent);
                        }
                        if !plan.graph.passes[step_index].after.contains(&parent) {
                            plan.graph.passes[step_index].after.push(parent);
                        }
                    }
                    for &acc in &prior.accesses {
                        if !aliasing_from.contains(&acc) {
                            aliasing_from.push(acc);
                        }
                    }
                }
            }
            if !aliasing_from.is_empty() {
                if let Some(existing) = plan.steps[start]
                    .barriers
                    .iter_mut()
                    .find(|b| b.resource == r && b.to == first_access)
                {
                    existing.discard = true;
                    for acc in aliasing_from {
                        if !existing.from.contains(&acc) {
                            existing.from.push(acc);
                        }
                    }
                } else {
                    plan.steps[start].barriers.push(Barrier {
                        resource: r,
                        from: aliasing_from,
                        to: first_access,
                        range: None,
                        discard: true,
                    });
                }
            }
            arena.size = next_size;
            arena.occupants.push(ImageOccupant {
                resource: r,
                range,
                last: intervals[r.0].last,
                accesses: intervals[r.0].accesses.clone(),
            });
            result.saved_bytes += saved;
        }
        for arena in arenas.into_iter().filter(|a| a.occupants.len() > 1) {
            let id = result.image_arenas.len();
            result.image_arenas.push(ArenaPlan {
                memory_type: arena.memory_type,
                size: arena.size,
                leader_name: arena.leader_name,
            });
            for occ in arena.occupants {
                result.image_aliases.insert(
                    occ.resource,
                    ImageAlias {
                        arena: id,
                        offset: occ.range.start,
                    },
                );
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::FrameGraph;

    fn graph(second_queue: Queue, order: bool, late_read: bool) -> Result<FramePlan> {
        let mut g = FrameGraph::new([1, 1]);
        let storage = Storage::Buffer {
            bytes: 4096,
            initial: None,
        };
        let a = g.resource("A", storage.clone());
        let b = g.resource("B", storage);
        let write = |r| Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(&[]),
                bindings: vec![(r, Access::ComputeWrite)],
                push: vec![],
            },
            groups: [1; 3],
        };
        let first = g.pass("write A", write(a));
        let second = g.pass("write B", write(b));
        // The probe observes both producers even when its display output is constant.
        g.mark_external_effect(first)?;
        g.mark_external_effect(second)?;
        g.passes[second].queue = second_queue;
        if order {
            g.passes[second].after.push(first);
        }
        if late_read {
            let read = g.pass(
                "read A",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![(a, Access::ComputeRead)],
                        push: vec![],
                    },
                    groups: [1; 3],
                },
            );
            g.mark_external_effect(read)?;
            g.passes[read].after.push(second);
        }
        let output = g.input("output", vec![0; 64 * 64 * 4]);
        g.set_output(output);
        g.compile()
    }

    #[test]
    fn retention_excludes_both_alias_leaders_and_successors_only_when_enabled() -> Result<()> {
        for marker in [Resource(0), Resource(1)] {
            for enabled in [false, true] {
                let mut plan = graph(Queue::Compute, false, false)?;
                plan.commands.graph.retain_buffer_capacity(marker);
                let reuse = Reuse::plan_with(&mut plan, 1, enabled, |_, _| None);
                assert_eq!(reuse.groups.is_empty(), enabled);
            }
        }
        Ok(())
    }

    #[test]
    fn smaller_successor_reuses_capacity_only_after_all_readers() -> Result<()> {
        for (ordered, expected) in [(true, true), (false, false)] {
            let mut p = graph(Queue::Graphics, ordered, false)?;
            if let Storage::Buffer { bytes, .. } = &mut p.commands.graph.resources[1].1 {
                *bytes = 3072
            }
            let reuse = Reuse::plan(&mut p, 3);
            assert_eq!(reuse.groups.contains_key(&Resource(1)), expected);
        }
        Ok(())
    }
    #[test]
    fn scratch_has_a_private_allocation_and_requires_a_gpu_write() -> Result<()> {
        let mut plan = graph(Queue::Compute, false, false)?;
        plan.commands.graph.scratch_owners.insert(Resource(0), 7);
        assert!(Reuse::plan(&mut plan, 1).groups.is_empty());
        let mut graph = FrameGraph::new([1, 1]);
        let scratch = graph.scratch_buffer("test rays", 7, 64);
        assert!(!graph.host_readable_buffer(scratch));
        let image = graph.resource(
            "image",
            Storage::Image(ImageDesc::new([1, 1], ImageFormat::Rgba32Float)),
        );
        graph.pass(
            "premature read",
            Op::WritePixels {
                image,
                buffer: scratch,
            },
        );
        let output = graph.input("output", vec![0; 16]);
        graph.set_output(output);
        assert!(
            graph
                .compile()
                .err()
                .unwrap()
                .to_string()
                .contains("uninitialized")
        );
        Ok(())
    }

    #[test]
    fn persistent_cluster_version_table_cannot_back_a_temporary() -> Result<()> {
        let mut plan = graph(Queue::Compute, false, false)?;
        plan.commands.graph.cluster_caches.insert(
            Resource(0),
            ClusterCache {
                output: Resource(2),
                parameters: Resource(2),
                sources: vec![],
                force_rebuild: false,
            },
        );
        assert!(Reuse::plan(&mut plan, 1).groups.is_empty());
        Ok(())
    }

    #[test]
    fn device_owned_versions_cannot_be_selected_for_a_host_read() {
        for counter in [false, true] {
            let mut frame = FrameGraph::new([1, 1]);
            let versions = frame.resource(
                "versions",
                Storage::Buffer {
                    bytes: 32,
                    initial: None,
                },
            );
            let out = frame.input("output", vec![0; 16]);
            frame.cluster_caches.insert(
                versions,
                ClusterCache {
                    output: out,
                    parameters: out,
                    sources: vec![],
                    force_rebuild: false,
                },
            );
            if counter {
                frame.pass(
                    "probe",
                    Op::Counters {
                        buffer: versions,
                        first: 0,
                        labels: vec!["version"],
                    },
                );
                frame.set_output(out);
            } else {
                frame.set_output(versions);
            }
            let err = frame.compile().err().expect("owned readback required");
            assert!(format!("{err:#}").contains(if counter {
                "frame-local"
            } else {
                "owned output"
            }));
        }
    }

    #[test]
    fn reuse_requires_all_prior_queue_uses_to_finish() -> Result<()> {
        for (q, count, dependency, late_read, bytes) in [
            (Queue::Graphics, 2, false, false, 0),
            (Queue::Graphics, 1, false, false, 4096),
            (Queue::Graphics, 2, true, false, 4096),
            (Queue::Graphics, 2, true, true, 0),
            (Queue::Compute, 2, false, true, 0),
        ] {
            let mut plan = graph(q, dependency, late_read)?;
            let reuse = Reuse::plan(&mut plan, count);
            assert_eq!(
                reuse.saved_bytes, bytes,
                "queues={count} queue={q:?} ordered={dependency} late_read={late_read}"
            );
            if bytes > 0 {
                assert_eq!(reuse.groups[&Resource(0)], reuse.groups[&Resource(1)]);
                assert!(
                    plan.steps[1].barriers.iter().any(
                        |b| b.resource == Resource(1) && b.from.contains(&Access::ComputeWrite)
                    )
                );
            }
        }
        Ok(())
    }

    #[test]
    fn transient_images_pack_non_overlapping_lifetimes_into_shared_arena() -> Result<()> {
        let mut g = FrameGraph::new([64, 64]);
        let big = g.resource(
            "hdr scratch",
            Storage::Image(ImageDesc::new([64, 64], ImageFormat::Rgba32Float)),
        );
        let half_a = g.resource(
            "ldr a",
            Storage::Image(ImageDesc::new([64, 64], ImageFormat::Rgba8)),
        );
        let half_b = g.resource(
            "ldr b",
            Storage::Image(ImageDesc::new([64, 64], ImageFormat::Rgba8)),
        );
        let output = g.input("output", vec![0; 64 * 64 * 4]);
        let p0 = g.pass(
            "write big",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![(big, Access::ImageWrite)],
                    push: vec![],
                },
                groups: [8, 8, 1],
            },
        );
        let p1 = g.pass(
            "consume big & produce half_a + half_b",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![(big, Access::ImageRead), (output, Access::ComputeWrite)],
                    push: vec![],
                },
                groups: [8, 8, 1],
            },
        );
        g.passes[p1].after.push(p0);
        // After p1 finishes reading `big` (64 KiB), `half_a` (16 KiB) and `half_b` (16 KiB) are live concurrently!
        let p2 = g.pass(
            "write both halves",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![(half_a, Access::ImageWrite), (half_b, Access::ImageWrite)],
                    push: vec![],
                },
                groups: [8, 8, 1],
            },
        );
        g.passes[p2].after.push(p1);
        g.mark_external_effect(p2)?;
        g.set_output(output);

        let mut plan = g.compile()?;
        let reuse = Reuse::plan_with(&mut plan, 1, true, |desc, _| {
            let bpp = match desc.format {
                ImageFormat::Rgba32Float => 16u64,
                ImageFormat::Rgba8 => 4u64,
                _ => 4u64,
            };
            Some(ImageAliasReq {
                size: u64::from(desc.extent[0]) * u64::from(desc.extent[1]) * bpp,
                alignment: 4096,
                memory_type: 0,
            })
        });
        // `big` = 65536 B, `half_a` = 16384 B (offset 0), `half_b` = 16384 B (offset 16384) -> all 3 share 1 64 KiB arena!
        assert_eq!(reuse.image_arenas.len(), 1);
        assert_eq!(reuse.image_arenas[0].size, 65536);
        assert_eq!(reuse.saved_bytes, 16384 + 16384);
        assert_eq!(reuse.image_aliases[&big].offset, 0);
        assert_eq!(reuse.image_aliases[&half_a].offset, 0);
        assert_eq!(reuse.image_aliases[&half_b].offset, 16384);
        let step_p2 = plan.steps.iter().find(|s| s.index == p2).unwrap();
        for target in [half_a, half_b] {
            let b = step_p2
                .barriers
                .iter()
                .find(|b| b.resource == target)
                .expect("aliasing discard barrier");
            assert!(b.discard);
            assert!(b.from.contains(&Access::ImageRead));
            assert!(b.from.contains(&Access::ImageWrite));
        }
        Ok(())
    }
}
