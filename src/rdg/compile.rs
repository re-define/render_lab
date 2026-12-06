//! Dependency extraction, topological queue scheduling, and barrier derivation.
use super::*;
use schedule_cache::Order;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct AccessHistory {
    // None denotes a producer from an earlier frame or a persistent allocation.
    uses: Vec<(Access, Option<Queue>)>,
}

impl AccessHistory {
    fn dependency(
        &mut self,
        resource: Resource,
        access: Access,
        queue: Queue,
        image: bool,
    ) -> Option<Barrier> {
        let current = (access, Some(queue));
        let seen = self.uses.contains(&current);
        let transition = image && self.uses.last().map(|u| u.0) != Some(access);
        let hazard = !self.uses.is_empty()
            && (access.writes() || !seen && self.uses.iter().any(|(a, _)| a.writes()));
        let barrier = (transition || hazard).then(|| {
            let mut from = Vec::new();
            for &(prior, _) in &self.uses {
                // A new buffer reader needs visibility of writes, independently on each queue.
                if (image || access.writes() || prior.writes()) && !from.contains(&prior) {
                    from.push(prior);
                }
            }
            Barrier {
                resource,
                from,
                to: access,
                discard: false,
            }
        });
        if access.writes() || image {
            self.uses.clear();
        }
        if self.uses.is_empty() || !seen {
            self.uses.push(current);
        }
        barrier
    }
}

pub struct Plan {
    pub(crate) template_hit: bool,
    pub(crate) template_miss: Option<serde_json::Value>,
    pub(crate) compile_ms: f64,
    pub(crate) queue_limit: usize,
    pub(crate) graph: Graph,
    pub(crate) steps: Vec<Step>,
    pub(crate) written: Vec<bool>,
    pub(crate) image_usage: Vec<ImageUsage>,
    /// Expanded descriptor and address-table uses in original pass order.
    pub(crate) pass_uses: Vec<Vec<(Resource, Access)>>,
    pub(crate) unused: BTreeSet<Resource>,
    pub(crate) culled_passes: usize,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ImageUsage {
    pub color_attachment: bool,
    pub sampled: bool,
    pub copy_source: bool,
    pub copy_destination: bool,
    pub storage: bool,
    pub descriptor_sampled: bool,
    pub descriptor_storage: bool,
}

pub(super) fn collect_image_usage(
    graph: &Graph,
    pass_uses: &[Vec<(Resource, Access)>],
) -> Vec<ImageUsage> {
    let mut image_usage = vec![ImageUsage::default(); graph.resources.len()];
    for uses in pass_uses {
        for &(handle, a) in uses {
            if graph.image_desc(handle).is_some() {
                let u = &mut image_usage[handle.0];
                u.descriptor_sampled |= a.is_sampled_image();
                u.descriptor_storage |= a.is_storage_image();
                u.sampled |= a.is_sampled_image() || a == Access::SdkImageRead;
                u.copy_source |= a == Access::CopySrc;
                u.color_attachment |= matches!(a, Access::ColorClear | Access::ColorLoad);
                u.copy_destination |= matches!(a, Access::CopyDst | Access::SdkImageWrite);
                u.storage |= a.is_storage_image() || a == Access::SdkImageWrite;
            }
        }
    }
    image_usage
}

/// Recompute per-step barriers, written flags, and image usage strictly over surviving passes
/// after dead-pass liveness culling so culled passes leave zero phantom or dropped transitions.
pub(super) fn rebuild_barriers_and_usage(plan: &mut Plan) {
    let graph = &plan.graph;
    plan.image_usage = collect_image_usage(graph, &plan.pass_uses);
    let expanded = (!graph.subranges.split.is_empty())
        .then(|| ranges::Expansion::build(graph, &plan.pass_uses));
    let unpartitioned;
    let (physical, track_uses) = match expanded.as_ref() {
        Some(ranges) => (&ranges.physical, &ranges.uses),
        None => {
            unpartitioned = (0..graph.resources.len()).map(Resource).collect();
            (&unpartitioned, &plan.pass_uses)
        }
    };
    let mut reads_only = vec![true; physical.len()];
    let mut written = vec![false; graph.resources.len()];
    for &(r, access) in track_uses.iter().flatten() {
        if access.writes() {
            reads_only[r.0] = false;
            written[physical[r.0].0] = true;
        }
    }
    let mut history: Vec<AccessHistory> = (0..physical.len())
        .map(|_| AccessHistory::default())
        .collect();
    for &r in &graph.index.histories {
        history[r.0].uses = vec![(Access::CopyDst, None), (Access::ComputeWrite, None)];
    }
    for &versions in &graph.index.cluster_caches {
        if let Some(cache) = graph.resource_meta[versions.0].cluster_cache.as_ref() {
            history[versions.0].uses = vec![(Access::ComputeWrite, None)];
            history[cache.output.0].uses = vec![
                (Access::AccelerationWrite, None),
                (Access::RayAcceleration, None),
            ];
        }
    }
    for (i, source) in physical.iter().enumerate().skip(graph.resources.len()) {
        history[i].uses = history[source.0].uses.clone();
    }
    for (track, &resource) in physical.iter().enumerate() {
        reads_only[track] &= history[track].uses.is_empty() && graph.image_desc(resource).is_none();
    }
    let mut layout_owner: Vec<Option<(Access, usize)>> = vec![None; physical.len()];
    for step in &mut plan.steps {
        let i = step.index;
        let queue = graph.passes[i].queue;
        let mut barriers = Vec::new();
        for &(track, a) in &track_uses[i] {
            if reads_only[track.0] {
                continue;
            }
            let r = physical[track.0];
            let image = graph.image_desc(r).is_some();
            if image {
                match layout_owner[track.0] {
                    Some((access, owner)) if access == a && !a.writes() => {
                        if graph.passes[owner].queue != queue && !step.parents.contains(&owner) {
                            step.parents.push(owner);
                        }
                    }
                    _ => layout_owner[track.0] = Some((a, i)),
                }
            }
            if let Some(barrier) = history[track.0].dependency(r, a, queue, image) {
                if !image
                    && graph.split_buffer(r)
                    && let Some(same) = barriers
                        .iter_mut()
                        .find(|b: &&mut Barrier| b.resource == r && b.to == a)
                {
                    for prior in barrier.from {
                        if !same.from.contains(&prior) {
                            same.from.push(prior);
                        }
                    }
                } else {
                    barriers.push(barrier);
                }
            }
        }
        step.barriers = barriers;
    }
    plan.written = written;
}

impl Plan {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
}

impl Graph {
    pub fn compile(self) -> Result<Plan> {
        self.compile_with(None)
    }

    pub(super) fn compile_with(self, mut compiler: Option<&mut Compiler>) -> Result<Plan> {
        let started = std::time::Instant::now();
        ensure!(
            self.extent
                .iter()
                .chain(&self.output_extent())
                .all(|&v| v > 0),
            "empty viewport"
        );
        ensure!(
            self.index
                .histories
                .iter()
                .filter_map(|r| self.resource_meta[r.0].history_key)
                .collect::<BTreeSet<_>>()
                .len()
                == self.index.histories.len(),
            "a history key may be declared only once per graph"
        );
        ensure!(
            self.resource_meta
                .iter()
                .enumerate()
                .all(|(i, m)| !m.flags.prefer_local
                    || matches!(self.resources.get(i), Some((_, Storage::Buffer { .. })))),
            "only buffers can request device-local placement"
        );
        if !self.index.upload_sources.is_empty() {
            let mut destinations = BTreeSet::new();
            for pass in &self.passes {
                if let Op::CopyImportedBuffers { copies } = &pass.op {
                    for copy in copies {
                        ensure!(
                            self.resource_meta
                                .get(copy.src.0)
                                .and_then(|m| m.upload_target)
                                == Some(copy.dst)
                                && destinations.insert(copy.dst),
                            "imported buffer requires its unique declared copy"
                        );
                    }
                }
            }
            ensure!(
                destinations.len() == self.index.upload_sources.len(),
                "missing imported buffer copy"
            );
        }
        for validator in &self.validators {
            validator(&self)?;
        }
        let mut defined = self
            .resources
            .iter()
            .map(|(_, s)| {
                matches!(
                    s,
                    Storage::Buffer {
                        initial: Some(_),
                        ..
                    }
                )
            })
            .collect::<Vec<_>>();
        for &r in self
            .index
            .histories
            .iter()
            .chain(&self.index.cluster_caches)
        {
            defined[r.0] = true;
        }
        for &table in &self.index.addresses {
            let Some(refs) = self.resource_meta[table.0].addresses.as_ref() else {
                continue;
            };
            for e in &refs.entries {
                ensure!(
                    matches!(
                        self.resources.get(e.resource.0),
                        Some((_, Storage::Buffer { bytes, .. }))
                            if e.byte_offset.is_multiple_of(4) && e.byte_offset <= *bytes as u64
                    ),
                    "invalid geometry address"
                );
            }
        }
        for (_, s) in &self.resources {
            match s {
                Storage::Buffer { bytes, initial } => {
                    ensure!(
                        *bytes > 0 && initial.as_ref().is_none_or(|v| v.len() <= *bytes),
                        "invalid buffer size"
                    );
                }
                Storage::Image(desc) => {
                    ensure!(
                        desc.extent.iter().all(|&d| d > 0)
                            && desc.depth > 0
                            && desc.mip_levels > 0
                            && desc.array_layers > 0
                            && (!matches!(desc.dimension, ImageViewDimension::Cube)
                                || desc.array_layers >= 6),
                        "invalid image dimensions"
                    );
                }
                _ => {}
            }
        }
        if let Some(template) = compiler.as_deref_mut().and_then(|c| c.lookup(&self)) {
            // Dispatch parameters, shader kinds and AS inputs belong to this frame even
            // when its order and barriers are identical. Never skip their validation.
            let mut tlas = BTreeMap::new();
            for (p, uses) in self.passes.iter().zip(&template.uses) {
                self.validate_pass(p, uses, &defined, &mut tlas)?;
                for &(r, a) in uses {
                    if a.writes() {
                        defined[r.0] = true;
                    }
                }
            }
            let mut plan = Plan {
                template_hit: true,
                template_miss: None,
                queue_limit: usize::MAX,
                graph: self,
                steps: template.steps.clone(),
                written: template.written.clone(),
                image_usage: template.images.clone(),
                pass_uses: template.uses.clone(),
                unused: Default::default(),
                culled_passes: 0,
                compile_ms: 0.,
            };
            plan.compile_ms = started.elapsed().as_secs_f64() * 1000.;
            return Ok(plan);
        }
        let pass_uses = self.expanded_uses()?;
        let image_usage = collect_image_usage(&self, &pass_uses);
        let expanded =
            (!self.subranges.split.is_empty()).then(|| ranges::Expansion::build(&self, &pass_uses));
        let unpartitioned;
        let (physical, track_uses) = match expanded.as_ref() {
            Some(ranges) => (&ranges.physical, &ranges.uses),
            None => {
                unpartitioned = (0..self.resources.len()).map(Resource).collect();
                (&unpartitioned, &pass_uses)
            }
        };
        let mut deps = vec![BTreeSet::new(); self.passes.len()];
        let mut writers = vec![None; physical.len()];
        let mut readers = vec![Vec::new(); physical.len()];
        let mut reads_only = vec![true; physical.len()];
        for &(r, access) in track_uses.iter().flatten() {
            if access.writes() {
                reads_only[r.0] = false;
            }
        }
        let mut visited = vec![usize::MAX; physical.len()];
        for r in &physical[self.resources.len()..] {
            defined.push(defined[r.0]);
        }
        let mut tlas_sources = BTreeMap::new();
        let mut image_read_epoch: Vec<Option<(Access, Vec<usize>)>> = vec![None; physical.len()];
        for (i, p) in self.passes.iter().enumerate() {
            self.validate_pass(p, &pass_uses[i], &defined, &mut tlas_sources)?;
            for &(r, a) in &track_uses[i] {
                let physical = *physical.get(r.0).context("unknown resource")?;
                let (name, s) = &self.resources[physical.0];
                ensure!(
                    visited[r.0] != i,
                    "{}: duplicate access to {name}, declare one read/write use",
                    p.name
                );
                visited[r.0] = i;
                ensure!(s.permits(a), "incompatible access to {name}");
                ensure!(
                    !a.writes() || self.resource_meta[physical.0].table.is_none(),
                    "write to read-only scene table {name}"
                );
                ensure!(
                    !a.reads() || defined[r.0],
                    "{} reads uninitialized {name}",
                    p.name
                );
                if reads_only[r.0] && s.image(self.extent).is_none() {
                    continue;
                }
                if s.image(self.extent).is_some() {
                    let epoch = &mut image_read_epoch[r.0];
                    if a.writes() {
                        *epoch = None;
                    } else {
                        // Every reader in this layout must follow the preceding incompatible
                        // readers. An explicit edge may reorder readers within the same layout.
                        if epoch.as_ref().is_none_or(|(usage, _)| *usage != a) {
                            *epoch = Some((a, readers[r.0].clone()));
                        }
                        deps[i].extend(&epoch.as_ref().unwrap().1);
                    }
                }
                if (!a.writes() || readers[r.0].is_empty())
                    && let Some(w) = writers[r.0]
                {
                    deps[i].insert(w);
                }
                if a.writes() {
                    deps[i].extend(readers[r.0].drain(..));
                    writers[r.0] = Some(i);
                    defined[r.0] = true;
                } else {
                    readers[r.0].push(i);
                }
            }
            for &j in &p.after {
                ensure!(j < self.passes.len(), "unknown pass");
                deps[i].insert(j);
            }
        }
        // Host writes to mapped inputs are flushed before queue submission. Submission
        // makes these writes visible to the device. GPU-persistent resources have separate provenance.
        let mut history: Vec<AccessHistory> = (0..physical.len())
            .map(|_| AccessHistory::default())
            .collect();
        for &r in &self.index.histories {
            history[r.0].uses = vec![(Access::CopyDst, None), (Access::ComputeWrite, None)];
        }
        // Each version table belongs to its retired frame-slot CLAS allocation.
        for &versions in &self.index.cluster_caches {
            if let Some(cache) = self.resource_meta[versions.0].cluster_cache.as_ref() {
                history[versions.0].uses = vec![(Access::ComputeWrite, None)];
                history[cache.output.0].uses = vec![
                    (Access::AccelerationWrite, None),
                    (Access::RayAcceleration, None),
                ];
            }
        }
        for (i, source) in physical.iter().enumerate().skip(self.resources.len()) {
            history[i].uses = history[source.0].uses.clone();
        }
        // Imported histories may carry last frame's GPU writes even if this graph
        // only reads them. Ordinary read-only buffers never need an intra-frame barrier.
        for (track, &resource) in physical.iter().enumerate() {
            reads_only[track] &=
                history[track].uses.is_empty() && self.image_desc(resource).is_none();
        }
        let mut dependents = vec![Vec::new(); deps.len()];
        let mut remaining = Vec::with_capacity(deps.len());
        for (id, parents) in deps.iter().enumerate() {
            remaining.push(parents.len());
            for &parent in parents {
                dependents[parent].push(id);
            }
        }
        let mut steps = Vec::with_capacity(deps.len());
        let mut layout_owner: Vec<Option<(Access, usize)>> = vec![None; physical.len()];
        let heights = if compiler
            .as_ref()
            .is_some_and(|c| c.order == Order::Critical)
        {
            schedule_cache::heights(&deps, &dependents)
        } else {
            vec![0; deps.len()]
        };
        // Three ordered ready sets avoid rescanning all independent passes to find the next queue.
        use std::cmp::Reverse;
        let key = |i: usize| (Reverse(heights[i]), i);
        let mut ready: [BTreeSet<_>; 3] = Default::default();
        for (i, &n) in remaining.iter().enumerate() {
            if n == 0 {
                ready[self.passes[i].queue as usize].insert(key(i));
            }
        }
        let mut previous_queue = None;
        while let Some((q, (_, i))) = ready
            .iter()
            .enumerate()
            .filter_map(|(q, set)| Some((q, *set.first()?)))
            .min_by_key(|&(q, (priority, i))| (priority, Some(q) != previous_queue, i))
        {
            ready[q].remove(&key(i));
            previous_queue = Some(q);
            let mut barriers = Vec::new();
            for &(track, a) in &track_uses[i] {
                if reads_only[track.0] {
                    continue;
                }
                let r = physical[track.0];
                let image = self.image_desc(r).is_some();
                if image {
                    match layout_owner[track.0] {
                        Some((access, owner)) if access == a && !a.writes() => {
                            // The first scheduled reader performed the transition. Consumers
                            // on another queue also need that edge even for read-only fanout.
                            if self.passes[owner].queue != self.passes[i].queue {
                                deps[i].insert(owner);
                            }
                        }
                        _ => layout_owner[track.0] = Some((a, i)),
                    }
                }
                if let Some(barrier) =
                    history[track.0].dependency(r, a, self.passes[i].queue, image)
                {
                    if !image
                        && self.split_buffer(r)
                        && let Some(same) = barriers
                            .iter_mut()
                            .find(|b: &&mut Barrier| b.resource == r && b.to == a)
                    {
                        for prior in barrier.from {
                            if !same.from.contains(&prior) {
                                same.from.push(prior);
                            }
                        }
                    } else {
                        barriers.push(barrier);
                    }
                }
            }
            for &child in &dependents[i] {
                remaining[child] -= 1;
                if remaining[child] == 0 {
                    ready[self.passes[child].queue as usize].insert(key(child));
                }
            }
            steps.push(Step {
                index: i,
                parents: deps[i].iter().copied().collect(),
                barriers,
            });
        }
        ensure!(steps.len() == self.passes.len(), "cyclic pass dependencies");
        let mut written = vec![false; self.resources.len()];
        for (track, writer) in writers.iter().enumerate() {
            written[physical[track].0] |= writer.is_some();
        }
        ensure!(
            self.index.resident_inputs.iter().all(|r| !written[r.0]),
            "resident input may not be written by a pass"
        );
        let mut plan = Plan {
            template_hit: false,
            template_miss: compiler.as_ref().and_then(|c| c.describe_miss(&self)),
            queue_limit: usize::MAX,
            compile_ms: 0.,
            graph: self,
            steps,
            written,
            image_usage,
            pass_uses,
            unused: Default::default(),
            culled_passes: 0,
        };
        if let Some(c) = compiler {
            c.remember(&plan);
        }
        plan.compile_ms = started.elapsed().as_secs_f64() * 1000.;
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute(g: &mut Graph, name: &str, bindings: Vec<(Resource, Access)>) -> usize {
        g.pass(
            name,
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings,
                    push: vec![],
                },
                groups: [1; 3],
            },
        )
    }

    #[test]
    fn dependencies_cover_fanout_and_overwrite() -> Result<()> {
        let mut g = Graph::new([32, 32]);
        let r = g.resource(
            "data",
            Storage::Buffer {
                bytes: 16,
                initial: None,
            },
        );
        compute(&mut g, "produce", vec![(r, Access::ComputeWrite)]);
        compute(&mut g, "a", vec![(r, Access::ComputeRead)]);
        compute(&mut g, "b", vec![(r, Access::ComputeRead)]);
        compute(&mut g, "overwrite", vec![(r, Access::ComputeWrite)]);
        let p = g.compile()?;
        assert_eq!(p.steps()[2].parents, vec![0]);
        assert!(p.steps()[2].barriers.is_empty());
        assert_eq!(p.steps()[3].parents, vec![1, 2]);
        Ok(())
    }

    #[test]
    fn submitted_uploads_and_queue_local_read_visibility() -> Result<()> {
        let mut g = Graph::new([1, 1]);
        let r = g.input("mapped", vec![0; 16]);
        compute(
            &mut g,
            "first host-backed read",
            vec![(r, Access::ComputeRead)],
        );
        compute(&mut g, "overwrite", vec![(r, Access::ComputeWrite)]);
        compute(&mut g, "local", vec![(r, Access::ComputeRead)]);
        compute(&mut g, "local again", vec![(r, Access::ComputeRead)]);
        let other = compute(&mut g, "other queue", vec![(r, Access::ComputeRead)]);
        g.passes[other].queue = Queue::Graphics;
        let plan = g.compile()?;
        let steps = plan.steps();
        assert!(steps[0].barriers.is_empty());
        assert_eq!(steps[1].barriers[0].from, [Access::ComputeRead]);
        assert_eq!(steps[2].barriers[0].from, [Access::ComputeWrite]);
        assert!(steps[3].barriers.is_empty());
        assert_eq!(steps[4].barriers[0].from, [Access::ComputeWrite]);
        Ok(())
    }

    #[test]
    fn sampled_image_fanout_waits_for_the_layout_transition() -> Result<()> {
        for reverse in [false, true] {
            let mut g = Graph::new([1, 1]);
            let image = g.resource("visibility", Storage::Color);
            let buffer = g.input("input", vec![0; 8]);
            g.pass("upload", Op::WritePixels { image, buffer });
            let a = compute(&mut g, "sample A", vec![(image, Access::ComputeSample)]);
            let b = compute(&mut g, "sample B", vec![(image, Access::ComputeSample)]);
            g.passes[b].queue = Queue::Graphics;
            if reverse {
                g.passes[a].after.push(b);
            }
            let plan = g.compile()?;
            let (first, second) = if reverse { (b, a) } else { (a, b) };
            assert_eq!(plan.steps()[1].index, first);
            let reader = &plan.steps()[2];
            assert_eq!(reader.index, second);
            assert!(reader.parents.contains(&first));
            assert!(reader.barriers.is_empty());
        }
        Ok(())
    }
}
