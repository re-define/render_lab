//! Per-view reuse of dependency order and barriers. Frame data and operations stay in the graph.
use super::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{Hash, Hasher},
    mem::Discriminant,
};

const MAX_CACHE_ENTRIES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Order {
    Local,
    Critical,
}

pub(crate) struct Compiler {
    entries: std::collections::VecDeque<Entry>,
    pub(super) order: Order,
    enabled: bool,
    profile: bool,
    last_entry_fp: Option<u64>,
}
impl Compiler {
    pub(crate) fn new(order: Order, enabled: bool) -> Self {
        Self {
            entries: Default::default(),
            order,
            enabled,
            profile: std::env::var_os("RENDER_LAB_PROFILE_GRAPH").is_some(),
            last_entry_fp: None,
        }
    }
    pub(crate) fn for_view() -> Self {
        let critical = std::env::var_os("RENDER_LAB_RDG_ORDER").is_some_and(|v| v == "critical");
        let enabled = std::env::var_os("RENDER_LAB_RDG_PLAN_CACHE").is_none_or(|v| v != "0");
        Self::new(
            if critical {
                Order::Critical
            } else {
                Order::Local
            },
            enabled,
        )
    }

    fn find_entry(&mut self, graph: &Graph) -> Option<usize> {
        if !self.enabled || self.entries.is_empty() {
            return None;
        }
        let ranges = ranges::NormalizedRanges::from_graph(graph);
        let fingerprint = graph_fingerprint(graph, &ranges);
        let index = self
            .entries
            .iter()
            .position(|entry| entry.matches(graph, &ranges, fingerprint))?;
        if index != 0 {
            let entry = self.entries.remove(index)?;
            self.entries.push_front(entry);
        }
        self.last_entry_fp = Some(fingerprint);
        Some(0)
    }

    pub(super) fn lookup(&mut self, graph: &Graph) -> Option<Arc<Template>> {
        self.last_entry_fp = None;
        self.find_entry(graph)?;
        Some(self.entries.front()?.template.clone())
    }

    pub(super) fn lookup_frame(
        &mut self,
        graph: &Graph,
    ) -> Option<(Arc<Template>, Arc<FrameTemplate>)> {
        self.last_entry_fp = None;
        self.find_entry(graph)?;
        let front = self.entries.front()?;
        let frame = front.frame_template.as_ref()?.clone();
        Some((front.template.clone(), frame))
    }

    pub(super) fn remember_frame(&mut self, frame: FrameTemplate) {
        if !self.enabled {
            return;
        }
        let Some(fp) = self.last_entry_fp.take() else {
            return;
        };
        if let Some(front) = self.entries.front_mut()
            && front.fingerprint == fp
        {
            front.frame_template = Some(Arc::new(frame));
        }
    }

    pub(super) fn describe_miss(&self, g: &Graph) -> Option<serde_json::Value> {
        if !self.profile {
            return None;
        }
        let Some(prev) = self.entries.front() else {
            return Some(serde_json::json!({"reason":"cold"}));
        };
        let names = prev.names.as_ref()?;
        fn changes<'a>(
            old: &[String],
            now: impl Iterator<Item = &'a str>,
        ) -> BTreeMap<String, i32> {
            let mut delta = BTreeMap::new();
            for n in old {
                *delta.entry(n.as_str()).or_insert(0) -= 1;
            }
            for n in now {
                *delta.entry(n).or_insert(0) += 1;
            }
            delta
                .into_iter()
                .filter(|(_, v)| *v != 0)
                .map(|(n, v)| (n.to_owned(), v))
                .collect()
        }
        let pass_changes = changes(&names.0, g.passes.iter().map(|p| p.name.as_str()));
        let resource_changes = changes(&names.1, g.resources.iter().map(|p| p.0.as_str()));
        let ranges = ranges::NormalizedRanges::from_graph(g);
        let reason = prev.mismatch(g, &ranges).unwrap_or("cold");
        let first = match reason {
            "pass count" | "pass structure" | "bindings" => g
                .passes
                .iter()
                .enumerate()
                .find(|(i, p)| {
                    names.0.get(*i) != Some(&p.name)
                        || prev.passes.get(*i).is_none_or(|(q, op, deps)| {
                            *q != p.queue
                                || *op != std::mem::discriminant(&p.op)
                                || *deps != p.after
                        })
                        || prev.bindings.get(*i).is_none_or(|v| *v != p.op.uses())
                })
                .map(|(_, p)| p.name.as_str()),
            "resource count" | "resource type" => g
                .resources
                .iter()
                .enumerate()
                .find(|(i, (n, s))| {
                    names.1.get(*i) != Some(n)
                        || prev.resources.get(*i) != Some(&ResourceShape::from(s))
                })
                .map(|(_, p)| p.0.as_str()),
            "addresses" => g
                .index
                .addresses
                .iter()
                .find(|&&r| {
                    let Some(v) = g.resource_meta[r.0].addresses.as_ref() else {
                        return false;
                    };
                    prev.addresses.get(&r).is_none_or(|a| {
                        a.follow_pointees != v.follow_pointees
                            || !a.iter().copied().eq(v.iter().map(|b| b.resource))
                    })
                })
                .map(|r| g.resources[r.0].0.as_str()),
            _ => None,
        };
        Some(
            serde_json::json!({"reason":reason,"first":first,"passes":pass_changes,"resources":resource_changes}),
        )
    }

    pub(super) fn remember(&mut self, plan: &Plan) {
        self.last_entry_fp = None;
        let graph = &plan.graph;
        // Bound each shape and the number of variants retained per view.
        if !self.enabled
            || graph.passes.len() > 4096
            || graph.resources.len() > 32768
            || graph.passes.iter().map(|p| p.after.len()).sum::<usize>() > 65536
            || graph.subranges.slice_count() > 65536
            || plan.pass_uses.iter().map(|t| t.len()).sum::<usize>() > 65536
            || plan
                .steps
                .iter()
                .map(|s| s.parents.len() + s.barriers.len())
                .sum::<usize>()
                > 131072
            || graph
                .index
                .addresses
                .iter()
                .filter_map(|r| graph.resource_meta[r.0].addresses.as_ref())
                .map(|t| t.len())
                .sum::<usize>()
                > 65536
        {
            return;
        }
        if self.entries.len() == MAX_CACHE_ENTRIES {
            self.entries.pop_back();
        }
        let ranges = ranges::NormalizedRanges::from_graph(graph);
        let fingerprint = graph_fingerprint(graph, &ranges);
        let blas_topologies = collect_blas_topologies(graph);
        self.last_entry_fp = Some(fingerprint);
        self.entries.push_front(Entry {
            fingerprint,
            names: self.profile.then(|| {
                (
                    graph.passes.iter().map(|p| p.name.clone()).collect(),
                    graph.resources.iter().map(|r| r.0.clone()).collect(),
                )
            }),
            extent: graph.extent,
            output_extent: graph.output_extent(),
            resources: graph
                .resources
                .iter()
                .map(|(_, s)| ResourceShape::from(s))
                .collect(),
            passes: graph
                .passes
                .iter()
                .map(|p| (p.queue, std::mem::discriminant(&p.op), p.after.clone()))
                .collect(),
            bindings: graph.passes.iter().map(|p| p.op.uses()).collect(),
            addresses: graph
                .index
                .addresses
                .iter()
                .filter_map(|&table| {
                    let refs = graph.resource_meta[table.0].addresses.as_ref()?;
                    Some((
                        table,
                        AddressTable {
                            entries: refs.iter().map(|e| e.resource).collect(),
                            follow_pointees: refs.follow_pointees,
                        },
                    ))
                })
                .collect(),
            children: graph.index.cluster_children.clone(),
            ranges,
            histories: graph.index.histories.clone(),
            versions: graph
                .index
                .cluster_caches
                .iter()
                .filter_map(|&v| {
                    let c = graph.resource_meta[v.0].cluster_cache.as_ref()?;
                    Some((v, c.output, c.parameters))
                })
                .collect(),
            blas_topologies,
            tables: graph.index.tables.clone(),
            resident: graph.index.resident_inputs.clone(),
            template: Arc::new(Template {
                uses: plan.pass_uses.clone(),
                steps: plan.steps.clone(),
                written: plan.written.clone(),
                images: plan.image_usage.clone(),
                program_sigs: graph
                    .passes
                    .iter()
                    .map(|p| p.op.program().map(|d| (d.shader, d.push.len())))
                    .collect(),
            }),
            frame_template: None,
        });
    }
}

pub(super) struct Template {
    pub uses: Vec<Vec<(Resource, Access)>>,
    pub steps: Vec<Step>,
    pub written: Vec<bool>,
    pub images: Vec<ImageUsage>,
    pub program_sigs: Vec<Option<(Shader, usize)>>,
}

pub(super) struct FrameTemplate {
    pub live: Vec<bool>,
    pub remap: Vec<usize>,
    pub culled_passes: usize,
    pub steps: Vec<Step>,
    pub written: Vec<bool>,
    pub images: Vec<ImageUsage>,
    pub pass_uses: Vec<Vec<(Resource, Access)>>,
    pub unused: BTreeSet<Resource>,
}

#[derive(PartialEq, Eq, Hash)]
enum ResourceShape {
    Buffer(bool),
    Color,
    Depth,
    Image(ImageDesc),
    Acceleration(Discriminant<AccelerationShape>),
}
impl From<&Storage> for ResourceShape {
    fn from(storage: &Storage) -> Self {
        match storage {
            Storage::Buffer { initial, .. } => Self::Buffer(initial.is_some()),
            Storage::Color => Self::Color,
            Storage::Depth => Self::Depth,
            Storage::Image(desc) => Self::Image(*desc),
            Storage::Acceleration(shape) => Self::Acceleration(std::mem::discriminant(shape)),
        }
    }
}

fn collect_blas_topologies(g: &Graph) -> Vec<(usize, Resource)> {
    let mut out = Vec::new();
    for (idx, p) in g.passes.iter().enumerate() {
        if let Op::BuildBlas { builds } = &p.op {
            for b in builds {
                out.push((idx, b.topology));
            }
        }
    }
    out
}

fn uses_match(expected: &[(Resource, Access)], op: &Op) -> bool {
    let mut idx = 0usize;
    let mut ok = true;
    op.for_each_use(|r, a| {
        if ok {
            if expected.get(idx) == Some(&(r, a)) {
                idx += 1;
            } else {
                ok = false;
            }
        }
    });
    ok && idx == expected.len()
}

struct FnvHasher(u64);
impl FnvHasher {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}
impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn graph_fingerprint(g: &Graph, ranges: &ranges::NormalizedRanges) -> u64 {
    let mut h = FnvHasher::new();
    g.extent.hash(&mut h);
    g.output_extent().hash(&mut h);
    g.passes.len().hash(&mut h);
    g.resources.len().hash(&mut h);
    ranges.hash(&mut h);
    g.index.cluster_children.hash(&mut h);
    g.index.resident_inputs.hash(&mut h);
    g.index.histories.hash(&mut h);
    g.index.tables.hash(&mut h);
    for &table in &g.index.addresses {
        table.hash(&mut h);
        if let Some(refs) = g.resource_meta[table.0].addresses.as_ref() {
            refs.follow_pointees.hash(&mut h);
            refs.entries.len().hash(&mut h);
            for e in &refs.entries {
                e.resource.hash(&mut h);
            }
        }
    }
    for &v in &g.index.cluster_caches {
        if let Some(c) = g.resource_meta[v.0].cluster_cache.as_ref() {
            (v, c.output, c.parameters).hash(&mut h);
        }
    }
    for (_, s) in &g.resources {
        ResourceShape::from(s).hash(&mut h);
    }
    for (idx, p) in g.passes.iter().enumerate() {
        p.queue.hash(&mut h);
        std::mem::discriminant(&p.op).hash(&mut h);
        p.after.hash(&mut h);
        p.op.for_each_use(|r, a| {
            r.hash(&mut h);
            a.hash(&mut h);
        });
        if let Op::BuildBlas { builds } = &p.op {
            for b in builds {
                (idx, b.topology).hash(&mut h);
            }
        }
    }
    h.finish()
}

struct Entry {
    fingerprint: u64,
    names: Option<(Vec<String>, Vec<String>)>,
    extent: [u32; 2],
    output_extent: [u32; 2],
    resources: Vec<ResourceShape>,
    passes: Vec<(Queue, Discriminant<Op>, Vec<usize>)>,
    bindings: Vec<Vec<(Resource, Access)>>,
    addresses: BTreeMap<Resource, AddressTable<Resource>>,
    children: Vec<(Resource, Resource)>,
    ranges: ranges::NormalizedRanges,
    histories: Vec<Resource>,
    versions: Vec<(Resource, Resource, Resource)>,
    blas_topologies: Vec<(usize, Resource)>,
    tables: Vec<Resource>,
    resident: Vec<Resource>,
    template: Arc<Template>,
    frame_template: Option<Arc<FrameTemplate>>,
}
impl Entry {
    fn matches(&self, g: &Graph, ranges: &ranges::NormalizedRanges, fingerprint: u64) -> bool {
        self.fingerprint == fingerprint && self.mismatch(g, ranges).is_none()
    }
    fn mismatch(&self, g: &Graph, ranges: &ranges::NormalizedRanges) -> Option<&'static str> {
        if self.extent != g.extent {
            return Some("extent");
        }
        if self.output_extent != g.output_extent() {
            return Some("output extent");
        }
        if self.passes.len() != g.passes.len() {
            return Some("pass count");
        }
        if self.resources.len() != g.resources.len() {
            return Some("resource count");
        }
        if self.ranges != *ranges {
            return Some("ranges");
        }
        if self.addresses.len() != g.index.addresses.len() {
            return Some("addresses");
        }
        if !self
            .addresses
            .iter()
            .zip(&g.index.addresses)
            .all(|((ka, va), kb)| {
                let Some(vb) = g.resource_meta[kb.0].addresses.as_ref() else {
                    return false;
                };
                ka == kb
                    && va.follow_pointees == vb.follow_pointees
                    && va.len() == vb.len()
                    && va.iter().zip(&vb.entries).all(|(&a, b)| a == b.resource)
            })
        {
            return Some("addresses");
        }
        if self.children != g.index.cluster_children {
            return Some("cluster children");
        }
        if self.resident != g.index.resident_inputs {
            return Some("resident inputs");
        }
        if self.histories != g.index.histories {
            return Some("histories");
        }
        if self.tables != g.index.tables {
            return Some("tables");
        }
        if !self
            .versions
            .iter()
            .copied()
            .eq(g.index.cluster_caches.iter().filter_map(|&v| {
                let c = g.resource_meta[v.0].cluster_cache.as_ref()?;
                Some((v, c.output, c.parameters))
            }))
        {
            return Some("cluster caches");
        }
        let mut blas_idx = 0usize;
        for (idx, p) in g.passes.iter().enumerate() {
            if let Op::BuildBlas { builds } = &p.op {
                for b in builds {
                    if self.blas_topologies.get(blas_idx) != Some(&(idx, b.topology)) {
                        return Some("blas topologies");
                    }
                    blas_idx += 1;
                }
            }
        }
        if blas_idx != self.blas_topologies.len() {
            return Some("blas topologies");
        }
        if !self
            .resources
            .iter()
            .zip(&g.resources)
            .all(|(a, (_, b))| *a == ResourceShape::from(b))
        {
            return Some("resource type");
        }
        if !self
            .passes
            .iter()
            .zip(&g.passes)
            .all(|((queue, op, after), p)| {
                *queue == p.queue && *op == std::mem::discriminant(&p.op) && *after == p.after
            })
        {
            return Some("pass structure");
        }
        if !self
            .bindings
            .iter()
            .zip(&g.passes)
            .all(|(uses, p)| uses_match(uses, &p.op))
        {
            return Some("bindings");
        }
        None
    }
}

/// Longest downstream dependency path in pass units. A reverse traversal also handles
/// explicit forward references. The compiler's normal topological check rejects cycles.
pub(super) fn heights(parents: &[BTreeSet<usize>], children: &[Vec<usize>]) -> Vec<usize> {
    let mut count: Vec<_> = children.iter().map(|t| t.len()).collect();
    let mut ends: Vec<_> = (0..count.len()).filter(|&i| count[i] == 0).collect();
    let mut height = vec![1; count.len()];
    while let Some(i) = ends.pop() {
        for &p in &parents[i] {
            height[p] = height[p].max(height[i] + 1);
            count[p] -= 1;
            if count[p] == 0 {
                ends.push(p);
            }
        }
    }
    height
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dispatch_graph(value: u8, offset: u64, end: usize, queue: Queue) -> Result<Graph> {
        let mut g = Graph::new([1, 1]);
        let args = g.input("arguments", vec![value; 16]);
        let dst = g.input("result", vec![0; 16]);
        let pass = g.pass(
            "producer",
            Op::ComputeIndirect {
                program: Dispatch {
                    shader: Shader::Compute(&[]),
                    bindings: vec![(dst, Access::ComputeWrite)],
                    push: vec![value; 4],
                },
                args,
                offset,
            },
        );
        g.buffer_ranges(pass, dst, vec![(0..end, Access::ComputeWrite)])?;
        g.passes[pass].queue = queue;
        g.pass("read", Op::HostRead(dst));
        Ok(g)
    }

    #[test]
    fn alternating_frame_shapes_keep_exact_barriers_and_validate_each_dispatch() -> Result<()> {
        let mut compiler = Compiler::new(Order::Local, true);
        // 8 covers a strict prefix (2 tracks) while 16 covers the whole buffer (1 track).
        for (frame, end) in [8, 16, 8, 16].into_iter().enumerate() {
            let graph = || dispatch_graph(frame as u8, 0, end, Queue::Compute);
            let reference = graph()?.compile()?;
            let plan = graph()?.compile_with(Some(&mut compiler))?;
            assert_eq!(plan.template_hit, frame >= 2);
            assert_eq!(plan.steps, reference.steps);
            assert_eq!(plan.pass_uses, reference.pass_uses);
        }
        Ok(())
    }

    #[test]
    fn template_reuses_dependencies_but_checks_current_commands_and_ranges() -> Result<()> {
        let mut compiler = Compiler::new(Order::Local, true);
        let first = dispatch_graph(1, 0, 8, Queue::Compute)?.compile_with(Some(&mut compiler))?;
        assert!(!first.template_hit);
        let hit = dispatch_graph(3, 4, 8, Queue::Compute)?.compile_with(Some(&mut compiler))?;
        let uncached = dispatch_graph(3, 4, 8, Queue::Compute)?.compile()?;
        assert!(hit.template_hit);
        assert_eq!(hit.steps, uncached.steps);
        assert_eq!(hit.written, uncached.written);
        assert!(
            matches!(&hit.graph.passes[0].op, Op::ComputeIndirect { program, offset: 4, .. } if program.push == [3; 4])
        );
        assert!(
            dispatch_graph(5, 8, 8, Queue::Compute)?
                .compile_with(Some(&mut compiler))
                .err()
                .unwrap()
                .to_string()
                .contains("indirect argument range")
        );
        let mut resized = dispatch_graph(1, 0, 8, Queue::Compute)?;
        resized.resources[0].1 = Storage::Buffer {
            bytes: 12,
            initial: Some(vec![0; 12].into()),
        };
        assert!(resized.compile_with(Some(&mut compiler))?.template_hit);
        // Shifting the split point inside the same 2-track partial-write topology reuses the plan.
        assert!(
            dispatch_graph(7, 0, 12, Queue::Compute)?
                .compile_with(Some(&mut compiler))?
                .template_hit
        );
        // Covering the full buffer changes the normalized track count (2 -> 1) and recompiles.
        assert!(
            !dispatch_graph(7, 0, 16, Queue::Compute)?
                .compile_with(Some(&mut compiler))?
                .template_hit
        );
        assert!(
            !dispatch_graph(7, 0, 16, Queue::Graphics)?
                .compile_with(Some(&mut compiler))?
                .template_hit
        );
        let mut cycle = dispatch_graph(7, 0, 16, Queue::Graphics)?;
        cycle.passes[0].after.push(1);
        assert!(cycle.compile_with(Some(&mut compiler)).is_err());
        Ok(())
    }

    #[test]
    fn normalized_ranges_hit_on_shifted_boundaries_and_miss_on_gaps_or_overlaps() -> Result<()> {
        let make =
            |bytes: usize, a: std::ops::Range<usize>, b: std::ops::Range<usize>| -> Result<Graph> {
                let mut g = Graph::new([1, 1]);
                let dst = g.resource(
                    "pool",
                    Storage::Buffer {
                        bytes,
                        initial: None,
                    },
                );
                let p0 = g.pass(
                    "write_a",
                    Op::Compute {
                        program: Dispatch {
                            shader: Shader::Compute(&[]),
                            bindings: vec![(dst, Access::ComputeWrite)],
                            push: vec![],
                        },
                        groups: [1; 3],
                    },
                );
                let p1 = g.pass(
                    "write_b",
                    Op::Compute {
                        program: Dispatch {
                            shader: Shader::Compute(&[]),
                            bindings: vec![(dst, Access::ComputeWrite)],
                            push: vec![],
                        },
                        groups: [1; 3],
                    },
                );
                g.buffer_ranges(p0, dst, vec![(a, Access::ComputeWrite)])?;
                g.buffer_ranges(p1, dst, vec![(b, Access::ComputeWrite)])?;
                g.pass("read", Op::HostRead(dst));
                Ok(g)
            };

        let mut compiler = Compiler::new(Order::Local, true);
        let first = make(16, 0..8, 8..16)?.compile_with(Some(&mut compiler))?;
        assert!(!first.template_hit);
        assert!(first.steps[0].parents.is_empty() && first.steps[1].parents.is_empty());

        // Shifted byte boundary and resized pool with identical 2-track disjoint coverage hits!
        let shifted = make(24, 0..16, 16..24)?.compile_with(Some(&mut compiler))?;
        assert!(shifted.template_hit);
        assert_eq!(shifted.steps, make(24, 0..16, 16..24)?.compile()?.steps);

        // Introducing an uncovered gap must miss and fail uninitialized validation.
        assert!(
            make(16, 0..8, 10..16)?
                .compile_with(Some(&mut compiler))
                .err()
                .unwrap()
                .to_string()
                .contains("uninitialized")
        );

        // Introducing an overlap must miss and serialize p1 after p0.
        let overlap = make(16, 0..10, 6..16)?.compile_with(Some(&mut compiler))?;
        assert!(!overlap.template_hit);
        assert_eq!(overlap.steps[1].parents, vec![0]);
        Ok(())
    }

    #[test]
    fn pointer_table_changes_and_buffer_initialization_invalidate_templates() -> Result<()> {
        let graph = |swap: bool, initialized: bool| {
            let mut g = Graph::new([1, 1]);
            let a = g.resource(
                "a",
                Storage::Buffer {
                    bytes: 16,
                    initial: initialized.then(|| vec![0; 16].into()),
                },
            );
            let b = g.input("b", vec![0; 16]);
            let table = g.address_table(vec![if swap { b } else { a }]);
            g.pass(
                "read pointers",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![(table, Access::ComputeRead)],
                        push: vec![],
                    },
                    groups: [1; 3],
                },
            );
            g
        };
        let mut compiler = Compiler::new(Order::Local, true);
        assert!(
            !graph(false, true)
                .compile_with(Some(&mut compiler))?
                .template_hit
        );
        assert!(
            graph(false, true)
                .compile_with(Some(&mut compiler))?
                .template_hit
        );
        let swap = graph(true, true).compile_with(Some(&mut compiler))?;
        assert!(!swap.template_hit);
        assert_eq!(swap.pass_uses, graph(true, true).compile()?.pass_uses);
        assert!(
            graph(false, false)
                .compile_with(Some(&mut compiler))
                .is_err()
        );
        Ok(())
    }

    fn branches(root: usize) -> Graph {
        let mut g = Graph::new([1, 1]);
        for name in ["side effect", "last", "first", "middle"] {
            g.pass(
                name,
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![],
                        push: vec![],
                    },
                    groups: [1; 3],
                },
            );
        }
        g.passes[1].after.push(3);
        g.passes[3].after.push(2);
        let output = g.input("exported value", vec![0; 4]);
        let export = g.pass("export", Op::ExportBuffer(output));
        g.passes[export].after.push(root);
        g
    }

    #[test]
    fn stable_schedule_rechecks_liveness_and_critical_order_supports_forward_edges() -> Result<()> {
        let mut compiler = Compiler::new(Order::Critical, true);
        let plan = branches(1).compile_with(Some(&mut compiler))?;
        let order = plan.steps.iter().map(|s| s.index).collect::<Vec<_>>();
        assert_eq!(&order[..2], &[2, 3]);
        let live = branches(1).compile_frame_with(Some(&mut compiler))?;
        assert!(live.template_hit);
        assert_eq!(live.culled_passes, 1);
        let changed = branches(0).compile_frame_with(Some(&mut compiler))?;
        assert!(!changed.template_hit);
        let live = branches(0).compile_frame_with(Some(&mut compiler))?;
        assert!(live.template_hit);
        assert_eq!(live.culled_passes, 3);
        assert_eq!(live.graph.passes[0].name, "side effect");
        Ok(())
    }

    #[test]
    fn volatile_acceleration_counts_and_post_liveness_frames_hit_cache() -> Result<()> {
        let make = |tris: u32, verts: u32| {
            let mut g = Graph::new([4, 4]);
            let vb = g.input("vb", vec![0; (verts as usize) * 32]);
            let ib = g.input("ib", vec![0; (tris as usize) * 12]);
            let topo = g.input("topo", vec![0; 4]);
            let dead = g.input("dead", vec![0; 16]);
            let blas = g.resource(
                "blas",
                Storage::Acceleration(AccelerationShape::Triangles {
                    count: tris,
                    vertices: verts,
                }),
            );
            let tlas = g.resource(
                "tlas",
                Storage::Acceleration(AccelerationShape::Instances { count: 1 }),
            );
            let out = g.local_buffer("out", 64);
            g.pass(
                "dead pass",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![(dead, Access::ComputeWrite)],
                        push: vec![],
                    },
                    groups: [1; 3],
                },
            );
            g.pass(
                "blas",
                Op::BuildBlas {
                    builds: vec![BlasBuild {
                        vertices: vb,
                        vertex_offset: 0,
                        indices: ib,
                        topology: topo,
                        output: blas,
                    }],
                },
            );
            g.pass(
                "tlas",
                Op::BuildTlas {
                    instances: vec![RayInstance::new(blas, [0.0; 12], 0)],
                    output: tlas,
                },
            );
            g.pass(
                "ray",
                Op::RayQuery {
                    groups: [1; 3],
                    tlas,
                    blases: vec![blas],
                    program: Dispatch {
                        shader: Shader::Compute(&[]),
                        bindings: vec![(out, Access::ComputeWrite)],
                        push: vec![],
                    },
                },
            );
            g.pass("export", Op::ExportBuffer(out));
            g
        };
        let mut compiler = Compiler::new(Order::Local, true);
        let cold = make(4, 12).compile_frame_with(Some(&mut compiler))?;
        assert!(!cold.template_hit);
        assert_eq!(cold.culled_passes, 1);
        assert!(cold.unused.contains(&Resource(3)));

        // Different triangle/vertex counts in AccelerationShape still hit the cached post-liveness template!
        let warm = make(10, 30).compile_frame_with(Some(&mut compiler))?;
        let reference = make(10, 30).compile_frame()?;
        assert!(warm.template_hit);
        assert_eq!(warm.culled_passes, reference.culled_passes);
        assert_eq!(warm.steps, reference.steps);
        assert_eq!(warm.unused, reference.unused);
        assert_eq!(warm.graph.passes.len(), reference.graph.passes.len());
        Ok(())
    }
}
