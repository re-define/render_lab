//! Dependency extraction, topological queue scheduling, and barrier derivation.
use super::*;
use schedule_cache::Order;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct AccessHistory {
    // None denotes a producer from an earlier frame or a persistent allocation.
    uses: Vec<(Access, Option<Queue>)>,
    // Prior non-disjoint accesses that any new queue entering an active
    // ComputeDisjointWrite epoch must synchronize against.
    disjoint_pre: AccessMask,
}

impl AccessHistory {
    fn dependency(
        &mut self,
        resource: Resource,
        access: Access,
        queue: Queue,
        image: bool,
        subresource: ImageSubresource,
    ) -> Option<Barrier> {
        let current = (access, Some(queue));
        if !image && access.is_disjoint_write() {
            if self.uses.iter().any(|(a, _)| !a.is_disjoint_write()) {
                self.disjoint_pre = self.uses.iter().map(|&(a, _)| a).collect();
                self.uses.clear();
            }
            if !self.uses.contains(&current) {
                self.uses.push(current);
                return (!self.disjoint_pre.is_empty()).then_some(Barrier {
                    resource,
                    from: self.disjoint_pre,
                    to: access,
                    subresource,
                    discard: false,
                });
            }
            return None;
        }
        self.disjoint_pre = AccessMask::EMPTY;
        let seen = self.uses.contains(&current);
        let transition = image && self.uses.last().map(|u| u.0) != Some(access);
        let hazard = !self.uses.is_empty()
            && (access.writes() || !seen && self.uses.iter().any(|(a, _)| a.writes()));
        let barrier = (transition || hazard).then(|| {
            let mut from = AccessMask::EMPTY;
            for &(prior, _) in &self.uses {
                // A new buffer reader needs visibility of writes, independently on each queue.
                if image || access.writes() || prior.writes() {
                    from.insert(prior);
                }
            }
            Barrier {
                resource,
                from,
                to: access,
                subresource,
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

enum TrackDeps {
    Exclusive {
        writer: Option<usize>,
        readers: Vec<usize>,
    },
    Disjoint {
        pre_fence: Vec<usize>,
        writers: Vec<usize>,
        readers: Vec<usize>,
    },
}

impl Default for TrackDeps {
    fn default() -> Self {
        Self::Exclusive {
            writer: None,
            readers: Vec::new(),
        }
    }
}

impl TrackDeps {
    fn has_writer(&self) -> bool {
        match self {
            Self::Exclusive { writer, .. } => writer.is_some(),
            Self::Disjoint { writers, .. } => !writers.is_empty(),
        }
    }

    fn record_access(&mut self, pass: usize, access: Access, deps: &mut BTreeSet<usize>) {
        if access.is_disjoint_write() {
            match std::mem::take(self) {
                Self::Exclusive { writer, readers } => {
                    let pre_fence = if !readers.is_empty() {
                        readers
                    } else {
                        writer.into_iter().collect()
                    };
                    deps.extend(&pre_fence);
                    *self = Self::Disjoint {
                        pre_fence,
                        writers: vec![pass],
                        readers: Vec::new(),
                    };
                }
                Self::Disjoint {
                    pre_fence,
                    mut writers,
                    readers,
                } => {
                    if readers.is_empty() {
                        deps.extend(&pre_fence);
                        writers.push(pass);
                        *self = Self::Disjoint {
                            pre_fence,
                            writers,
                            readers,
                        };
                    } else {
                        deps.extend(&readers);
                        *self = Self::Disjoint {
                            pre_fence: readers,
                            writers: vec![pass],
                            readers: Vec::new(),
                        };
                    }
                }
            }
        } else if access.writes() {
            match std::mem::take(self) {
                Self::Exclusive { writer, readers } => {
                    if !readers.is_empty() {
                        deps.extend(readers);
                    } else if let Some(w) = writer {
                        deps.insert(w);
                    }
                }
                Self::Disjoint {
                    writers, readers, ..
                } => {
                    if !readers.is_empty() {
                        deps.extend(readers);
                    } else {
                        deps.extend(writers);
                    }
                }
            }
            *self = Self::Exclusive {
                writer: Some(pass),
                readers: Vec::new(),
            };
        } else {
            match self {
                Self::Exclusive { writer, readers } => {
                    if let Some(w) = *writer {
                        deps.insert(w);
                    }
                    readers.push(pass);
                }
                Self::Disjoint {
                    writers, readers, ..
                } => {
                    deps.extend(writers.iter().copied());
                    readers.push(pass);
                }
            }
        }
    }

    fn current_readers(&self) -> &[usize] {
        match self {
            Self::Exclusive { readers, .. } | Self::Disjoint { readers, .. } => readers,
        }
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

fn init_access_history(
    graph: &Graph,
    physical: &[Resource],
    reads_only: &mut [bool],
) -> Vec<AccessHistory> {
    // Host writes to mapped inputs are flushed before queue submission. Submission
    // makes these writes visible to the device. GPU-persistent resources have separate provenance.
    let mut history: Vec<AccessHistory> = (0..physical.len())
        .map(|_| AccessHistory::default())
        .collect();
    for &r in &graph.index.histories {
        history[r.0].uses = vec![(Access::CopyDst, None), (Access::ComputeWrite, None)];
    }
    // Each version table belongs to its retired frame-slot CLAS allocation.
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
    // Imported histories may carry last frame's GPU writes even if this graph
    // only reads them. Ordinary read-only buffers never need an intra-frame barrier.
    for (track, &resource) in physical.iter().enumerate() {
        reads_only[track] &= history[track].uses.is_empty() && graph.image_desc(resource).is_none();
    }
    history
}

fn coalesce_split_image_barriers(barriers: &mut Vec<Barrier>) {
    let mut i = 0;
    while i < barriers.len() {
        let mut j = i + 1;
        while j < barriers.len() {
            let a = barriers[i];
            let b = barriers[j];
            if a.resource == b.resource
                && a.from == b.from
                && a.to == b.to
                && a.discard == b.discard
                && a.subresource.base_layer == b.subresource.base_layer
                && a.subresource.layer_count == b.subresource.layer_count
                && a.subresource.mip_count != u32::MAX
                && b.subresource.mip_count != u32::MAX
                && a.subresource.base_mip + a.subresource.mip_count == b.subresource.base_mip
            {
                barriers[i].subresource.mip_count += b.subresource.mip_count;
                barriers.remove(j);
            } else {
                j += 1;
            }
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_step_barriers(
    graph: &Graph,
    pass_idx: usize,
    track_uses: &[(Resource, Access)],
    physical: &[Resource],
    subresources: Option<&[ImageSubresource]>,
    reads_only: &[bool],
    history: &mut [AccessHistory],
    layout_owner: &mut [Option<(Access, usize)>],
    mut on_layout_parent: impl FnMut(usize),
) -> Vec<Barrier> {
    let queue = graph.passes[pass_idx].queue;
    let mut barriers = Vec::new();
    let mut split_image_barriers = false;
    for &(track, a) in track_uses {
        if reads_only[track.0] {
            continue;
        }
        let r = physical[track.0];
        let image = graph.image_desc(r).is_some();
        if image {
            match layout_owner[track.0] {
                Some((access, owner)) if access == a && !a.writes() => {
                    // The first scheduled reader performed the transition. Consumers
                    // on another queue also need that edge even for read-only fanout.
                    if graph.passes[owner].queue != queue {
                        on_layout_parent(owner);
                    }
                }
                _ => layout_owner[track.0] = Some((a, pass_idx)),
            }
        }
        let subresource = if image {
            subresources.map_or(ImageSubresource::ALL, |s| s[track.0])
        } else {
            ImageSubresource::ALL
        };
        if let Some(barrier) = history[track.0].dependency(r, a, queue, image, subresource) {
            if !image && graph.split_buffer(r) {
                if let Some(same) = barriers
                    .iter_mut()
                    .find(|b: &&mut Barrier| b.resource == r && b.to == a)
                {
                    same.from.union_assign(barrier.from);
                } else {
                    barriers.push(barrier);
                }
            } else if image && graph.subranges.split.contains(&r) {
                split_image_barriers = true;
                if let Some(same) = barriers.iter_mut().find(|b: &&mut Barrier| {
                    b.resource == r
                        && b.from == barrier.from
                        && b.to == barrier.to
                        && b.discard == barrier.discard
                        && b.subresource.base_mip == barrier.subresource.base_mip
                        && b.subresource.mip_count == barrier.subresource.mip_count
                        && b.subresource.layer_count != u32::MAX
                        && barrier.subresource.layer_count != u32::MAX
                        && b.subresource.base_layer + b.subresource.layer_count
                            == barrier.subresource.base_layer
                }) {
                    same.subresource.layer_count += barrier.subresource.layer_count;
                } else {
                    barriers.push(barrier);
                }
            } else {
                barriers.push(barrier);
            }
        }
    }
    if split_image_barriers {
        coalesce_split_image_barriers(&mut barriers);
    }
    barriers
}

/// Recompute per-step barriers, written flags, and image usage strictly over surviving passes
/// after dead-pass liveness culling so culled passes leave zero phantom or dropped transitions.
pub(super) fn rebuild_barriers_and_usage(plan: &mut Plan) {
    let graph = &plan.graph;
    plan.image_usage = collect_image_usage(graph, &plan.pass_uses);
    let expanded = (!graph.subranges.split.is_empty())
        .then(|| ranges::Expansion::build(graph, &plan.pass_uses));
    let unpartitioned;
    let (physical, subresources, track_uses) = match expanded.as_ref() {
        Some(ranges) => (
            &ranges.physical,
            Some(ranges.subresources.as_slice()),
            &ranges.uses,
        ),
        None => {
            unpartitioned = (0..graph.resources.len()).map(Resource).collect();
            (&unpartitioned, None, &plan.pass_uses)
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
    let mut history = init_access_history(graph, physical, &mut reads_only);
    let mut layout_owner: Vec<Option<(Access, usize)>> = vec![None; physical.len()];
    for step in &mut plan.steps {
        let i = step.index;
        let parents = &mut step.parents;
        step.barriers = collect_step_barriers(
            graph,
            i,
            &track_uses[i],
            physical,
            subresources,
            &reads_only,
            &mut history,
            &mut layout_owner,
            |owner| {
                if !parents.contains(&owner) {
                    parents.push(owner);
                }
            },
        );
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

    pub(super) fn validate_graph_header(&self) -> Result<Vec<bool>> {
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
            validator(self)?;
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
        Ok(defined)
    }

    pub(super) fn validate_template_passes(
        &self,
        template: &schedule_cache::Template,
        defined: &mut [bool],
    ) -> Result<()> {
        // Dispatch parameters, shader kinds and AS inputs belong to this frame even
        // when its order and barriers are identical. Skip only SPIR-V descriptor
        // reflection when shader & push length match the validated template.
        let mut tlas = BTreeMap::new();
        for ((p, uses), &cached_sig) in self
            .passes
            .iter()
            .zip(&template.uses)
            .zip(&template.program_sigs)
        {
            let current_sig = p.op.program().map(|d| (d.shader, d.push.len()));
            let skip_spirv = current_sig == cached_sig;
            self.validate_pass(p, uses, defined, &mut tlas, skip_spirv)?;
            for &(r, a) in uses {
                if a.writes() {
                    defined[r.0] = true;
                }
            }
        }
        Ok(())
    }

    pub(super) fn compile_with(self, mut compiler: Option<&mut Compiler>) -> Result<Plan> {
        let started = std::time::Instant::now();
        let mut defined = self.validate_graph_header()?;
        if let Some(template) = compiler.as_deref_mut().and_then(|c| c.lookup(&self)) {
            self.validate_template_passes(&template, &mut defined)?;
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
        let (physical, subresources, track_uses) = match expanded.as_ref() {
            Some(ranges) => (
                &ranges.physical,
                Some(ranges.subresources.as_slice()),
                &ranges.uses,
            ),
            None => {
                unpartitioned = (0..self.resources.len()).map(Resource).collect();
                (&unpartitioned, None, &pass_uses)
            }
        };
        let mut deps = vec![BTreeSet::new(); self.passes.len()];
        let mut track_deps: Vec<TrackDeps> =
            (0..physical.len()).map(|_| TrackDeps::default()).collect();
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
            self.validate_pass(p, &pass_uses[i], &defined, &mut tlas_sources, false)?;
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
                            *epoch = Some((a, track_deps[r.0].current_readers().to_vec()));
                        }
                        deps[i].extend(&epoch.as_ref().unwrap().1);
                    }
                }
                track_deps[r.0].record_access(i, a, &mut deps[i]);
                if a.writes() {
                    defined[r.0] = true;
                }
            }
            for &j in &p.after {
                ensure!(j < self.passes.len(), "unknown pass");
                deps[i].insert(j);
            }
        }
        let mut history = init_access_history(&self, physical, &mut reads_only);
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
            let barriers = collect_step_barriers(
                &self,
                i,
                &track_uses[i],
                physical,
                subresources,
                &reads_only,
                &mut history,
                &mut layout_owner,
                |owner| {
                    deps[i].insert(owner);
                },
            );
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
        for (track, state) in track_deps.iter().enumerate() {
            written[physical[track].0] |= state.has_writer();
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
        assert_eq!(
            steps[1].barriers[0].from,
            AccessMask::from_access(Access::ComputeRead)
        );
        assert_eq!(
            steps[2].barriers[0].from,
            AccessMask::from_access(Access::ComputeWrite)
        );
        assert!(steps[3].barriers.is_empty());
        assert_eq!(
            steps[4].barriers[0].from,
            AccessMask::from_access(Access::ComputeWrite)
        );
        Ok(())
    }

    #[test]
    fn disjoint_compute_writes_run_concurrently_without_waw_and_join_before_reader() -> Result<()> {
        let mut g = Graph::new([16, 16]);
        let dst = g.resource(
            "shaded",
            Storage::Buffer {
                bytes: 256,
                initial: None,
            },
        );
        let init = compute(&mut g, "clear", vec![(dst, Access::ComputeWrite)]);
        let bin_a = compute(&mut g, "bin A", vec![(dst, Access::ComputeDisjointWrite)]);
        let bin_b = compute(&mut g, "bin B", vec![(dst, Access::ComputeDisjointWrite)]);
        let read = compute(&mut g, "post", vec![(dst, Access::ComputeRead)]);
        let plan = g.compile()?;
        let step = |idx| plan.steps().iter().find(|s| s.index == idx).unwrap();
        assert_eq!(step(bin_a).parents, vec![init]);
        assert_eq!(step(bin_b).parents, vec![init]);
        assert_eq!(
            step(bin_a).barriers[0].from,
            AccessMask::from_access(Access::ComputeWrite)
        );
        // bin_b runs on the same queue after bin_a's pre-fence barrier -> zero WAW barrier!
        assert!(step(bin_b).barriers.is_empty());
        // Downstream reader joins ALL disjoint writers and receives a write->read barrier.
        assert_eq!(step(read).parents, vec![bin_a, bin_b]);
        assert_eq!(
            step(read).barriers[0].from,
            AccessMask::from_access(Access::ComputeDisjointWrite)
        );
        assert_eq!(step(read).barriers[0].to, Access::ComputeRead);
        Ok(())
    }

    #[test]
    fn image_subresource_tracks_independent_mips_and_coalesces_full_transitions() -> Result<()> {
        let mut g = Graph::new([16, 16]);
        let img = g.resource(
            "mip_chain",
            Storage::Image(ImageDesc::new([16, 16], ImageFormat::Rgba32Float).with_mip_levels(3)),
        );
        let p0 = compute(&mut g, "gen mip0", vec![(img, Access::ComputeImageWrite)]);
        g.image_subresource(p0, img, ImageSubresource::mip(0))?;
        let p1 = compute(&mut g, "gen mip1", vec![(img, Access::ComputeImageWrite)]);
        g.image_subresource(p1, img, ImageSubresource::mip(1))?;
        let p2 = compute(&mut g, "gen mip2", vec![(img, Access::ComputeImageWrite)]);
        g.image_subresource(p2, img, ImageSubresource::mip(2))?;
        // Independent mips can run concurrently, while sampling mip 0 waits only on p0.
        let s0 = compute(&mut g, "sample mip0", vec![(img, Access::ComputeSample)]);
        g.image_subresource(s0, img, ImageSubresource::mip(0))?;
        // Whole-image sample waits on all mip writers and transitions remaining mips.
        let s_all = compute(&mut g, "sample all", vec![(img, Access::ComputeSample)]);
        let plan = g.compile()?;
        let step = |idx| plan.steps().iter().find(|s| s.index == idx).unwrap();
        assert!(step(p0).parents.is_empty());
        assert!(step(p1).parents.is_empty());
        assert!(step(p2).parents.is_empty());
        assert_eq!(step(s0).parents, vec![p0]);
        assert_eq!(
            step(s0).barriers[0].subresource,
            ImageSubresource::mip_layer(0, 0)
        );
        // s_all needs p1 & p2 transitions (mip 0 is already ComputeSample); mips 1..3 coalesce into 1 barrier!
        assert!(step(s_all).parents.contains(&p1) && step(s_all).parents.contains(&p2));
        let mip_barriers: Vec<_> = step(s_all)
            .barriers
            .iter()
            .filter(|b| b.resource == img)
            .collect();
        assert_eq!(mip_barriers.len(), 1);
        assert_eq!(
            mip_barriers[0].subresource,
            ImageSubresource {
                base_mip: 1,
                mip_count: 2,
                base_layer: 0,
                layer_count: 1,
            }
        );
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
