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

#[derive(Clone, Copy, Default)]
pub(crate) struct ImageUsage {
    pub sampled: bool,
    pub copy_source: bool,
    pub copy_destination: bool,
    pub storage: bool,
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

    pub(super) fn compile_with(self, compiler: Option<&mut Compiler>) -> Result<Plan> {
        let use_cache = !self.subranges.split.is_empty()
            && std::env::var_os("RENDER_LAB_RDG_RANGE_CACHE").is_some_and(|v| v == "1");
        self.compile_plan(use_cache.then_some(&range_cache::CACHE), compiler)
    }

    #[cfg(test)]
    pub(super) fn compile_with_ranges(self, cache: Option<&range_cache::Cache>) -> Result<Plan> {
        self.compile_plan(cache, None)
    }

    fn compile_plan(
        self,
        cache: Option<&range_cache::Cache>,
        compiler: Option<&mut Compiler>,
    ) -> Result<Plan> {
        let started = std::time::Instant::now();
        ensure!(
            self.extent
                .iter()
                .chain(&self.output_extent())
                .all(|&v| v > 0),
            "empty viewport"
        );
        ensure!(
            self.histories
                .values()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                == self.histories.len(),
            "a history key may be declared only once per graph"
        );
        ensure!(
            self.local_buffers
                .iter()
                .all(|r| { matches!(self.resources.get(r.0), Some((_, Storage::Buffer { .. }))) }),
            "only buffers can request device-local placement"
        );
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
        for r in self.histories.keys().chain(self.cluster_caches.keys()) {
            defined[r.0] = true;
        }
        for refs in self.addresses.values() {
            for r in refs {
                ensure!(
                    matches!(self.resources.get(r.0), Some((_, Storage::Buffer { .. }))),
                    "invalid geometry address"
                );
            }
        }
        for (_, s) in &self.resources {
            if let Storage::Buffer { bytes, initial } = s {
                ensure!(
                    *bytes > 0 && initial.as_ref().is_none_or(|v| v.len() <= *bytes),
                    "invalid buffer size"
                );
            }
        }
        if let Some(template) = compiler.as_ref().and_then(|c| c.lookup(&self)) {
            // Dispatch parameters, shader kinds and AS inputs belong to this frame even
            // when its order and barriers are identical. Never skip their validation.
            let mut tlas = BTreeMap::new();
            for (p, uses) in self.passes.iter().zip(&template.uses) {
                self.validate_pass(p, &defined, &mut tlas)?;
                for &(r, a) in uses {
                    if a.writes() {
                        defined[r.0] = true;
                    }
                }
            }
            let mut plan = Plan {
                template_hit: true,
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
        let pass_uses: Vec<_> = self.passes.iter().map(|pass| self.uses(&pass.op)).collect();
        ensure!(
            pass_uses
                .iter()
                .flatten()
                .all(|(r, _)| r.0 < self.resources.len()),
            "unknown resource"
        );
        let expanded = range_cache::expand(&self, &pass_uses, cache);
        let unpartitioned;
        let (physical, track_uses) = match expanded.as_deref() {
            Some(ranges) => (&ranges.physical, &ranges.uses),
            None => {
                unpartitioned = (0..self.resources.len()).map(Resource).collect();
                (&unpartitioned, &pass_uses)
            }
        };
        let mut deps = vec![BTreeSet::new(); self.passes.len()];
        let mut writers = vec![None; physical.len()];
        let mut readers = vec![BTreeSet::new(); physical.len()];
        for r in &physical[self.resources.len()..] {
            defined.push(defined[r.0]);
        }
        let mut tlas_sources = BTreeMap::new();
        let mut image_read_epoch: Vec<Option<(Access, Vec<usize>)>> =
            vec![None; self.resources.len()];
        let mut image_usage = vec![ImageUsage::default(); self.resources.len()];
        for (i, p) in self.passes.iter().enumerate() {
            self.validate_pass(p, &defined, &mut tlas_sources)?;
            let mut seen = BTreeSet::new();
            for &(r, a) in &track_uses[i] {
                let physical = *physical.get(r.0).context("unknown resource")?;
                let (name, s) = &self.resources[physical.0];
                ensure!(
                    seen.insert(r),
                    "{}: duplicate access to {name}, declare one read/write use",
                    p.name
                );
                ensure!(s.permits(a), "incompatible access to {name}");
                ensure!(
                    !a.writes() || !self.tables.contains_key(&physical),
                    "write to read-only scene table {name}"
                );
                ensure!(
                    !a.reads() || defined[r.0],
                    "{} reads uninitialized {name}",
                    p.name
                );
                if s.image(self.extent).is_some() {
                    image_usage[r.0].sampled |=
                        matches!(a, Access::ComputeSample | Access::SdkImageRead);
                    image_usage[r.0].copy_source |= a == Access::CopySrc;
                    image_usage[r.0].copy_destination |=
                        matches!(a, Access::CopyDst | Access::SdkImageWrite);
                    image_usage[r.0].storage |= a == Access::SdkImageWrite;
                    let epoch = &mut image_read_epoch[r.0];
                    if a.writes() {
                        *epoch = None;
                    } else {
                        // Every reader in this layout must follow the preceding incompatible
                        // readers. An explicit edge may reorder readers within the same layout.
                        if epoch.as_ref().is_none_or(|(usage, _)| *usage != a) {
                            *epoch = Some((a, readers[r.0].iter().copied().collect()));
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
                    deps[i].append(&mut readers[r.0]);
                    writers[r.0] = Some(i);
                    defined[r.0] = true;
                } else {
                    readers[r.0].insert(i);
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
        for r in self.histories.keys() {
            history[r.0].uses = vec![(Access::CopyDst, None), (Access::ComputeWrite, None)];
        }
        // Each version table belongs to its retired frame-slot CLAS allocation.
        for (versions, cache) in &self.cluster_caches {
            history[versions.0].uses = vec![(Access::ComputeWrite, None)];
            history[cache.output.0].uses = vec![
                (Access::AccelerationWrite, None),
                (Access::RayAcceleration, None),
            ];
        }
        for (i, source) in physical.iter().enumerate().skip(self.resources.len()) {
            history[i].uses = history[source.0].uses.clone();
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
        let mut layout_owner: Vec<Option<(Access, usize)>> = vec![None; self.resources.len()];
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
                let r = physical[track.0];
                let image = self.image_desc(r).is_some();
                if image {
                    match layout_owner[r.0] {
                        Some((access, owner)) if access == a && !a.writes() => {
                            // The first scheduled reader performed the transition. Consumers
                            // on another queue also need that edge even for read-only fanout.
                            if self.passes[owner].queue != self.passes[i].queue {
                                deps[i].insert(owner);
                            }
                        }
                        _ => layout_owner[r.0] = Some((a, i)),
                    }
                }
                if let Some(barrier) =
                    history[track.0].dependency(r, a, self.passes[i].queue, image)
                {
                    if self.split_buffer(r)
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
            self.resident_inputs.iter().all(|r| !written[r.0]),
            "resident input may not be written by a pass"
        );
        let mut plan = Plan {
            template_hit: false,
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
