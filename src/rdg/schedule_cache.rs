//! Per-view reuse of dependency order and barriers. Frame data and operations stay in the graph.
use super::*;
use std::{collections::BTreeMap, mem::Discriminant};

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
}
impl Compiler {
    pub(crate) fn new(order: Order, enabled: bool) -> Self {
        Self {
            entries: Default::default(),
            order,
            enabled,
            profile: std::env::var_os("RENDER_LAB_PROFILE_GRAPH").is_some(),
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

    pub(super) fn lookup(&mut self, graph: &Graph) -> Option<&Template> {
        let index = self.entries.iter().position(|entry| entry.matches(graph))?;
        if index != 0 {
            let entry = self.entries.remove(index)?;
            self.entries.push_front(entry);
        }
        Some(&self.entries.front()?.template)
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
        let reason = prev.mismatch(g).unwrap_or("cold");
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
                .addresses
                .iter()
                .find(|(k, v)| {
                    prev.addresses
                        .get(k)
                        .is_none_or(|a| !a.iter().copied().eq(v.iter().map(|b| b.resource)))
                })
                .map(|(r, _)| g.resources[r.0].0.as_str()),
            _ => None,
        };
        Some(
            serde_json::json!({"reason":reason,"first":first,"passes":pass_changes,"resources":resource_changes}),
        )
    }

    pub(super) fn remember(&mut self, plan: &Plan) {
        let graph = &plan.graph;
        // Bound each shape and the number of variants retained per view.
        if !self.enabled
            || graph.passes.len() > 4096
            || graph.resources.len() > 32768
            || graph.passes.iter().map(|p| p.after.len()).sum::<usize>() > 65536
            || graph.subranges.slice_count() > 65536
            || plan.pass_uses.iter().map(Vec::len).sum::<usize>() > 65536
            || plan
                .steps
                .iter()
                .map(|s| s.parents.len() + s.barriers.len())
                .sum::<usize>()
                > 131072
            || graph.addresses.values().map(Vec::len).sum::<usize>() > 65536
        {
            return;
        }
        if self.entries.len() == 4 {
            self.entries.pop_back();
        }
        self.entries.push_front(Entry {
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
                .addresses
                .iter()
                .map(|(&table, refs)| (table, refs.iter().map(|e| e.resource).collect()))
                .collect(),
            address_overrides: graph.address_overrides.clone(),
            children: graph.cluster_children.clone(),
            ranges: graph.subranges.clone(),
            range_sizes: graph.range_sizes().collect(),
            histories: graph.histories.keys().copied().collect(),
            versions: graph
                .cluster_caches
                .iter()
                .map(|(&v, c)| (v, c.output))
                .collect(),
            tables: graph.tables.keys().copied().collect(),
            resident: graph.resident_inputs.clone(),
            template: Template {
                uses: plan.pass_uses.clone(),
                steps: plan.steps.clone(),
                written: plan.written.clone(),
                images: plan.image_usage.clone(),
            },
        });
    }
}

pub(super) struct Template {
    pub uses: Vec<Vec<(Resource, Access)>>,
    pub steps: Vec<Step>,
    pub written: Vec<bool>,
    pub images: Vec<ImageUsage>,
}

#[derive(PartialEq, Eq)]
enum ResourceShape {
    Buffer(bool),
    Color,
    Depth,
    Image(ImageDesc),
    ImageView(Resource, ImageRange),
    Acceleration(AccelerationShape),
}
impl From<&Storage> for ResourceShape {
    fn from(storage: &Storage) -> Self {
        match storage {
            Storage::Buffer { initial, .. } => Self::Buffer(initial.is_some()),
            Storage::Color => Self::Color,
            Storage::Depth => Self::Depth,
            Storage::Image(desc) => Self::Image(*desc),
            Storage::ImageView { parent, range } => Self::ImageView(*parent, *range),
            Storage::Acceleration(shape) => Self::Acceleration(*shape),
        }
    }
}
struct Entry {
    names: Option<(Vec<String>, Vec<String>)>,
    extent: [u32; 2],
    output_extent: [u32; 2],
    resources: Vec<ResourceShape>,
    passes: Vec<(Queue, Discriminant<Op>, Vec<usize>)>,
    bindings: Vec<Vec<(Resource, Access)>>,
    addresses: BTreeMap<Resource, Vec<Resource>>,
    address_overrides: BTreeMap<Resource, Option<Access>>,
    children: BTreeMap<Resource, Resource>,
    ranges: ranges::Declarations,
    range_sizes: Vec<[usize; 2]>,
    histories: Vec<Resource>,
    versions: Vec<(Resource, Resource)>,
    tables: Vec<Resource>,
    resident: BTreeSet<Resource>,
    template: Template,
}
impl Entry {
    fn matches(&self, g: &Graph) -> bool {
        self.mismatch(g).is_none()
    }
    fn mismatch(&self, g: &Graph) -> Option<&'static str> {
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
        if self.ranges != g.subranges {
            return Some("ranges");
        }
        if !self.range_sizes.iter().copied().eq(g.range_sizes()) {
            return Some("range sizes");
        }
        if self.addresses.len() != g.addresses.len() {
            return Some("addresses");
        }
        if !self
            .addresses
            .iter()
            .zip(&g.addresses)
            .all(|((ka, va), (kb, vb))| {
                ka == kb && va.len() == vb.len() && va.iter().zip(vb).all(|(&a, b)| a == b.resource)
            })
        {
            return Some("addresses");
        }
        if self.address_overrides != g.address_overrides {
            return Some("address modes");
        }
        if self.children != g.cluster_children {
            return Some("cluster children");
        }
        if self.resident != g.resident_inputs {
            return Some("resident inputs");
        }
        if !self.histories.iter().eq(g.histories.keys()) {
            return Some("histories");
        }
        if !self.tables.iter().eq(g.tables.keys()) {
            return Some("tables");
        }
        if !self
            .versions
            .iter()
            .copied()
            .eq(g.cluster_caches.iter().map(|(&v, c)| (v, c.output)))
        {
            return Some("cluster caches");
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
            .all(|(uses, p)| *uses == p.op.uses())
        {
            return Some("bindings");
        }
        None
    }
}

/// Longest downstream dependency path in pass units. A reverse traversal also handles
/// explicit forward references. The compiler's normal topological check rejects cycles.
pub(super) fn heights(parents: &[BTreeSet<usize>], children: &[Vec<usize>]) -> Vec<usize> {
    let mut count: Vec<_> = children.iter().map(Vec::len).collect();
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
        for (frame, end) in [8, 12, 8, 12].into_iter().enumerate() {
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
    fn retained_capacity_is_validated_on_each_graph_and_survives_template_hits() -> Result<()> {
        let mut compiler = Compiler::new(Order::Local, true);
        for (frame, hint) in [None, Some(0), Some(4096), Some(8192), None]
            .into_iter()
            .enumerate()
        {
            let mut graph = dispatch_graph(1, 0, 8, Queue::Compute)?;
            if let Some(bytes) = hint {
                graph.reserve_buffer_capacity(Resource(1), bytes);
            }
            let plan = graph.compile_with(Some(&mut compiler))?;
            assert_eq!(plan.template_hit, frame > 0);
            assert_eq!(
                plan.graph.retained_capacity.get(&Resource(1)).copied(),
                hint
            );
        }
        let mut graph = dispatch_graph(1, 0, 8, Queue::Compute)?;
        graph.retain_buffer_capacity(Resource(1));
        graph.scratch_owners.insert(Resource(1), 123);
        let error = graph.compile_with(Some(&mut compiler)).err().unwrap();
        assert!(error.to_string().contains("ordinary frame buffer"));
        Ok(())
    }

    #[test]
    fn retained_capacity_rejects_resources_with_dedicated_ownership() {
        let special: [fn(&mut Graph) -> Resource; 6] = [
            |g| g.address_table(vec![]),
            |g| g.resource("image", Storage::Color),
            |g| g.history_buffer("history", 17, 16),
            |g| g.resident_input("asset", vec![0; 16].into()),
            |g| g.table("table", &Rows::new(&[1u32])),
            |_| Resource(100),
        ];
        for declare in special {
            let mut graph = Graph::new([1, 1]);
            let output = graph.input("output", vec![0; 4]);
            graph.pass("read output", Op::HostRead(output));
            let resource = declare(&mut graph);
            graph.retain_buffer_capacity(resource);
            let error = graph.compile().err().unwrap();
            assert!(error.to_string().contains("ordinary frame buffer"));
        }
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
        assert!(
            !dispatch_graph(7, 0, 12, Queue::Compute)?
                .compile_with(Some(&mut compiler))?
                .template_hit
        );
        assert!(
            !dispatch_graph(7, 0, 12, Queue::Graphics)?
                .compile_with(Some(&mut compiler))?
                .template_hit
        );
        let mut cycle = dispatch_graph(7, 0, 12, Queue::Graphics)?;
        cycle.passes[0].after.push(1);
        assert!(cycle.compile_with(Some(&mut compiler)).is_err());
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

    fn branches() -> Graph {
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
        g
    }

    #[test]
    fn stable_schedule_rechecks_liveness_and_critical_order_supports_forward_edges() -> Result<()> {
        let mut compiler = Compiler::new(Order::Critical, true);
        let plan = branches().compile_with(Some(&mut compiler))?;
        let order = plan.steps.iter().map(|s| s.index).collect::<Vec<_>>();
        assert_eq!(&order[..2], &[2, 3]);
        let mut g = branches();
        g.mark_external_effect(1)?;
        let live = g.compile_frame_with(Some(&mut compiler))?;
        assert!(live.template_hit);
        assert_eq!(live.culled_passes, 1);
        let mut g = branches();
        g.mark_external_effect(0)?;
        let live = g.compile_frame_with(Some(&mut compiler))?;
        assert!(live.template_hit);
        assert_eq!(live.culled_passes, 3);
        assert_eq!(live.graph.passes[0].name, "side effect");
        Ok(())
    }
}
