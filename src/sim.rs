//! Dependency-ordered simulation with immutable reads and deterministic deferred writes.
pub use crate::scene::TickRate;
mod clocks;
mod context;
pub mod exchange;
mod plan;
mod transforms;
mod undo;
use crate::scene::{Id, World};
use anyhow::Result;
pub use context::SystemContext;
use plan::Plan;
use rayon::{ThreadPool, prelude::*};
use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, OnceLock},
    time::Duration,
};
pub use transforms::{TransformBindings, TransformTargets};
use undo::Change;

pub type Edit = Box<dyn FnOnce(&mut World) + Send>;

/// The granularity at which simulation systems declare their dependencies.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SimulationData {
    /// Unknown access or structural changes (including spawning and deleting entities).
    World,
    /// Unbounded local transform access for systems that may visit any entity.
    LocalTransform,
    /// Access restricted to the IDs supplied by SimulationSystem::transform_targets.
    LocalTransformsById,
    /// Vertex data on mesh asset entities, including instance-local morph outputs.
    Mesh,
    ClipTracks,
    Hierarchy,
    Component(&'static str),
    Resource(&'static str),
}
impl SimulationData {
    fn is_transform(self) -> bool {
        matches!(self, Self::LocalTransform | Self::LocalTransformsById)
    }
    fn overlap(self, rhs: Self) -> Option<Self> {
        match (self, rhs) {
            (Self::World, other) | (other, Self::World) => Some(other),
            (a, b) if a.is_transform() && b.is_transform() => Some(Self::LocalTransform),
            (left, right) => (left == right).then_some(left),
        }
    }
}
impl fmt::Display for SimulationData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::World => f.write_str("World"),
            Self::LocalTransform => f.write_str("LocalTransform"),
            Self::LocalTransformsById => f.write_str("entity local transforms"),
            Self::Mesh => f.write_str("mesh geometry"),
            Self::ClipTracks => f.write_str("animation clip tracks"),
            Self::Hierarchy => f.write_str("entity parents"),
            Self::Component(key) => write!(f, "component {key}"),
            Self::Resource(key) => write!(f, "resource {key}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessDeclaration<R> {
    pub name: &'static str,
    pub reads: R,
    pub writes: R,
}
pub type SystemAccess<'a> = AccessDeclaration<&'a [SimulationData]>;
pub type SystemAccessReport = AccessDeclaration<Arc<[SimulationData]>>;
impl SystemAccessReport {
    fn view(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: self.name,
            reads: &self.reads,
            writes: &self.writes,
        }
    }
}
impl From<SystemAccess<'_>> for SystemAccessReport {
    fn from(spec: SystemAccess<'_>) -> Self {
        Self {
            name: spec.name,
            reads: spec.reads.into(),
            writes: spec.writes.into(),
        }
    }
}
impl SystemAccess<'_> {
    fn scoped(self) -> bool {
        self.reads.contains(&SimulationData::LocalTransformsById)
            || self.writes.contains(&SimulationData::LocalTransformsById)
    }
    fn require(&self, data: SimulationData, writing: bool) -> Result<()> {
        let declared = if writing { self.writes } else { self.reads };
        anyhow::ensure!(
            declared.contains(&SimulationData::World) || declared.contains(&data),
            "{}: undeclared {} of {data}",
            self.name,
            if writing { "write" } else { "read" }
        );
        Ok(())
    }
    fn hazards(
        self,
        next: Self,
        left_targets: Option<&TransformTargets>,
        right_targets: Option<&TransformTargets>,
    ) -> BTreeMap<(SimulationData, Option<Id>), &'static str> {
        let mut hazards = BTreeMap::new();
        for (kind, left, right, lw, rw) in [
            ("write/write", self.writes, next.writes, true, true),
            ("write/read", self.writes, next.reads, true, false),
            ("read/write", self.reads, next.writes, false, true),
        ] {
            for &a in left {
                for &b in right {
                    if let Some(data) = a.overlap(b) {
                        let id = if a.is_transform() && b.is_transform() {
                            let left = left_targets
                                .filter(|_| a == SimulationData::LocalTransformsById)
                                .map(|t| t.ids(lw));
                            let right = right_targets
                                .filter(|_| b == SimulationData::LocalTransformsById)
                                .map(|t| t.ids(rw));
                            let Some(witness) = transforms::overlap(left, right) else {
                                continue;
                            };
                            witness
                        } else {
                            None
                        };
                        hazards.entry((data, id)).or_insert(kind);
                    }
                }
            }
        }
        if hazards.is_empty()
            && (self.writes.contains(&SimulationData::World)
                || next.writes.contains(&SimulationData::World))
        {
            hazards.insert((SimulationData::World, None), "exclusive");
        }
        hazards
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Dependencies<R> {
    /// A stable, unique key for systems referenced by other modules.
    pub key: Option<&'static str>,
    pub after: R,
}

pub type SystemOrder<'a> = Dependencies<&'a [&'static str]>;
type InstalledOrder = Dependencies<Box<[&'static str]>>;
impl From<SystemOrder<'_>> for InstalledOrder {
    fn from(spec: SystemOrder<'_>) -> Self {
        Self {
            key: spec.key,
            after: spec.after.into(),
        }
    }
}

/// Implement this interface for systems that can share a parallel simulation batch.
pub trait SimulationSystem: Send + Sync {
    fn access(&self) -> SystemAccess<'_>;
    /// When all target IDs come from this system's immutable binding, supply them
    /// once per bound system instance. A rebind installs a replacement instance.
    fn bound_transforms(&self) -> Option<TransformTargets> {
        None
    }
    /// Resolve separate read and write sets from this snapshot. The selector may
    /// read its declared component inputs and should have no side effects.
    fn transform_targets(&self, _: &TransformBindings<'_>) -> Result<TransformTargets> {
        Ok(TransformTargets::default())
    }
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder::default()
    }
    fn run(&self, context: &mut SystemContext<'_>, dt: f32) -> Result<()>;
}

/// Compatibility interface. An opaque update can inspect and change the entire world.
pub trait System: Send + Sync {
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: std::any::type_name::<Self>(),
            reads: &[SimulationData::World],
            writes: &[SimulationData::World],
        }
    }
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder::default()
    }
    fn update(&self, world: &World, dt: f32) -> Result<Edit>;
    #[doc(hidden)]
    fn checked(self: Arc<Self>) -> Option<Arc<dyn SimulationSystem>> {
        None
    }
}
impl<T: SimulationSystem + 'static> System for T {
    fn access(&self) -> SystemAccess<'_> {
        SimulationSystem::access(self)
    }
    fn order(&self) -> SystemOrder<'_> {
        SimulationSystem::order(self)
    }
    fn checked(self: Arc<Self>) -> Option<Arc<dyn SimulationSystem>> {
        Some(self)
    }
    fn update(&self, world: &World, dt: f32) -> Result<Edit> {
        let access = SimulationSystem::access(self);
        let targets = match self.bound_transforms() {
            Some(targets) if access.scoped() => Some(transforms::BoundTargets::new(targets)),
            _ => resolve_targets(self, access, world)?,
        };
        let mut context = SystemContext::new(world, access, targets.as_ref());
        self.run(&mut context, dt)?;
        let changes = context.finish();
        Ok(Box::new(move |world| {
            for change in changes {
                change.apply(world, None);
            }
        }))
    }
}

fn resolve_targets(
    system: &dyn SimulationSystem,
    access: SystemAccess,
    world: &World,
) -> Result<Option<transforms::BoundTargets>> {
    if !access.scoped() {
        return Ok(None);
    }
    let targets = system.transform_targets(&TransformBindings { world, access })?;
    Ok(Some(transforms::BoundTargets::new(targets)))
}

enum Implementation {
    Checked(Arc<dyn SimulationSystem>),
    Opaque(Arc<dyn System>),
}
struct Entry {
    system: Implementation,
    profile_names: OnceLock<[Arc<str>; 2]>,
    access: SystemAccessReport,
    order: InstalledOrder,
    bound: Option<Arc<transforms::BoundTargets>>,
}
impl Entry {
    fn new(system: Arc<dyn System>) -> Self {
        if let Some(checked) = system.clone().checked() {
            Self {
                bound: checked
                    .bound_transforms()
                    .filter(|_| checked.access().scoped())
                    .map(|t| Arc::new(transforms::BoundTargets::new(t))),
                access: checked.access().into(),
                order: checked.order().into(),
                profile_names: OnceLock::new(),
                system: Implementation::Checked(checked),
            }
        } else {
            Self {
                access: SystemAccess {
                    name: system.access().name,
                    reads: &[SimulationData::World],
                    writes: &[SimulationData::World],
                }
                .into(),
                order: system.order().into(),
                profile_names: OnceLock::new(),
                system: Implementation::Opaque(system),
                bound: None,
            }
        }
    }
    fn targets(&self, world: &World) -> Result<Option<Arc<transforms::BoundTargets>>> {
        if let Some(bound) = &self.bound {
            return Ok(Some(bound.clone()));
        }
        match &self.system {
            Implementation::Checked(s) => {
                Ok(resolve_targets(s.as_ref(), self.access.view(), world)?.map(Arc::new))
            }
            Implementation::Opaque(_) => Ok(None),
        }
    }
    fn prepare(
        &self,
        world: &World,
        dt: f32,
        targets: Option<&transforms::BoundTargets>,
    ) -> Result<Vec<Change>> {
        match &self.system {
            Implementation::Checked(system) => {
                let mut context = SystemContext::new(world, self.access.view(), targets);
                system.run(&mut context, dt)?;
                Ok(context.finish())
            }
            Implementation::Opaque(system) => Ok(vec![Change::Whole(system.update(world, dt)?)]),
        }
    }
}

/// Counts committed commands and known matrix payloads. Opaque edits have no byte estimate.
#[derive(Default, Debug, Clone, Copy)]
pub struct CommitCounts {
    pub writes: usize,
    pub components: usize,
    pub pose_bytes: usize,
    pub undo_records: usize,
    pub undo_pose_bytes: usize,
}

/// Wall-clock intervals in the most recent tick, summed across its fixed substeps.
#[derive(Default, Debug, Clone, Copy)]
pub struct TickProfile {
    pub counts: CommitCounts,
    pub binding: Duration,
    pub evaluate: Duration,
    /// Exclusive of rollback preparation.
    pub commit: Duration,
    pub capture_undo: Duration,
    pub rollback: Duration,
}
fn timed<T>(counter: Option<&mut Duration>, work: impl FnOnce() -> T) -> T {
    if let Some(counter) = counter {
        let start = std::time::Instant::now();
        let result = work();
        *counter += start.elapsed();
        result
    } else {
        work()
    }
}
/// Per-system evaluation time (wall clock inside `run`, summed across substeps) for the
/// most recent tick. Commit time is reported separately in `TickProfile::commit`.
pub type SystemProfile = BTreeMap<Arc<str>, Duration>;

#[derive(Default)]
pub struct Schedule {
    services: std::collections::HashMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>,
    interrupted: bool,
    profiling: bool,
    profile: TickProfile,
    system_profile: SystemProfile,
    undo: undo::UndoArena,
    phases: Vec<Phase>,
    fixed_owners: std::collections::BTreeSet<&'static str>,
    compiled: OnceLock<std::result::Result<Plan, String>>,
}
#[derive(Default)]
struct Phase {
    frame_due: Option<f32>,
    entries: Vec<Entry>,
    automatic: bool,
    fixed: Option<FixedStep>,
    clock: Option<clocks::Declaration>,
    rate: TickRate,
    dropped_seconds: f64,
    memberships: Vec<Membership>,
    completed: u64,
}
pub type BindingCheck = Box<dyn Fn(&World) -> Result<bool> + Send + Sync>;
type SystemGroup = (Vec<Arc<dyn System>>, BindingCheck);
type BindSystems = dyn Fn(&World) -> Result<SystemGroup> + Send + Sync;
struct Membership {
    entries: std::ops::Range<usize>,
    component: &'static str,
    owners: Vec<Id>,
    hierarchy_source: Arc<()>,
    hierarchy_revision: u64,
    is_current: BindingCheck,
    bind: Box<BindSystems>,
}
impl Phase {
    fn refresh_membership(&mut self, world: &World) -> Result<()> {
        for membership in &mut self.memberships {
            let owners = world.entities.component_owners(membership.component);
            if Arc::ptr_eq(
                &membership.hierarchy_source,
                world.entities.hierarchy_source(),
            ) && owners == membership.owners
                && membership.hierarchy_revision == world.entities.hierarchy_revision()
                && (membership.is_current)(world)?
            {
                continue;
            }
            let (systems, check) = (membership.bind)(world)?;
            let replacement: Vec<_> = systems.into_iter().map(Entry::new).collect();
            let current = &mut self.entries[membership.entries.clone()];
            anyhow::ensure!(
                replacement.len() == current.len()
                    && replacement
                        .iter()
                        .zip(current.iter())
                        .all(|(a, b)| a.access == b.access && a.order == b.order),
                "membership refresh changed the declared simulation schedule"
            );
            for (entry, new) in current.iter_mut().zip(replacement) {
                *entry = new;
            }
            membership.is_current = check;
            membership.hierarchy_source = world.entities.hierarchy_source().clone();
            membership.hierarchy_revision = world.entities.hierarchy_revision();
            membership.owners.clear();
            membership.owners.extend_from_slice(owners);
        }
        Ok(())
    }
}
/// Modules using the same name share one clock, dependency graph, and substep transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FixedDomain {
    pub name: &'static str,
    pub step: Duration,
    pub max_steps: u32,
}

impl FixedDomain {
    /// Construct a fixed-rate clock from the movement simulation configuration.
    pub(crate) fn from_movement_config(
        name: &'static str,
        cfg: crate::config::simulation::Movement,
    ) -> Self {
        Self {
            name,
            step: cfg.fixed_step(),
            max_steps: cfg.max_fixed_steps,
        }
    }
}

type SystemFactory<B> = dyn Fn(&B) -> Arc<dyn System> + Send + Sync;

/// Independently registered systems share one immutable membership binding per rebuild.
pub struct BoundSystems<B> {
    factories: Vec<Box<SystemFactory<B>>>,
}
impl<B> Default for BoundSystems<B> {
    fn default() -> Self {
        Self {
            factories: Vec::new(),
        }
    }
}
impl<B: 'static> BoundSystems<B> {
    pub fn register<S: System + 'static>(
        &mut self,
        factory: impl Fn(&B) -> S + Send + Sync + 'static,
    ) {
        self.factories
            .push(Box::new(move |binding| Arc::new(factory(binding))));
    }
    pub fn install(
        self,
        schedule: &mut Schedule,
        domain: FixedDomain,
        world: &World,
        component: &'static str,
        bind: impl Fn(&World) -> Result<(B, BindingCheck)> + Send + Sync + 'static,
    ) -> Result<()> {
        schedule.bind_fixed_systems(domain, world, component, move |world| {
            let (binding, is_current) = bind(world)?;
            Ok((
                self.factories
                    .iter()
                    .map(|factory| factory(&binding))
                    .collect(),
                is_current,
            ))
        })
    }
}

struct FixedStep {
    seconds: f64,
    remainder: f64,
    max_steps: u32,
}

impl Schedule {
    /// One service per installation, including systems rebuilt after a streamed membership change.
    pub fn shared_service<T: Default + Send + Sync + 'static>(&mut self) -> Arc<T> {
        self.services
            .entry(std::any::TypeId::of::<T>())
            .or_insert_with(|| Arc::new(T::default()))
            .clone()
            .downcast::<T>()
            .unwrap()
    }
    pub fn add_system(&mut self, system: Arc<dyn System>) {
        self.compiled.take();
        if self.phases.last().is_none_or(|p| !p.automatic) {
            self.phases.push(Phase {
                automatic: true,
                ..Default::default()
            });
        }
        self.phases
            .last_mut()
            .unwrap()
            .entries
            .push(Entry::new(system));
    }
    pub fn stage(&mut self, systems: Vec<Arc<dyn System>>) {
        self.push_phase(systems, None);
    }
    fn push_phase(&mut self, systems: Vec<Arc<dyn System>>, fixed: Option<FixedStep>) {
        self.compiled.take();
        self.phases.push(Phase {
            entries: systems.into_iter().map(Entry::new).collect(),
            fixed,
            ..Default::default()
        });
    }
    pub fn fixed_stage(
        &mut self,
        step: Duration,
        max_steps: u32,
        systems: Vec<Arc<dyn System>>,
    ) -> Result<()> {
        anyhow::ensure!(
            !step.is_zero() && max_steps > 0,
            "invalid fixed simulation step"
        );
        self.push_phase(
            systems,
            Some(FixedStep {
                seconds: clocks::step_seconds(step),
                remainder: 0.,
                max_steps,
            }),
        );
        Ok(())
    }
    /// Only the first clock installing this shared integrator advances its free dynamics.
    pub(crate) fn claim_shared_integrator(&mut self, key: &'static str) -> bool {
        self.fixed_owners.insert(key)
    }

    /// Plugins can register independently, in any order within a named clock. Its position
    /// relative to other phases is determined by its first registration.
    pub fn add_fixed_system(&mut self, domain: FixedDomain, system: Arc<dyn System>) -> Result<()> {
        self.named_phase(clocks::Declaration::fixed(domain)?)?
            .entries
            .push(Entry::new(system));
        Ok(())
    }

    /// Related systems may share a costly binding rebuild while participating in the same
    /// dependency graph as independently registered systems in this clock.
    fn bind_fixed_systems(
        &mut self,
        domain: FixedDomain,
        world: &World,
        component: &'static str,
        bind: impl Fn(&World) -> Result<SystemGroup> + Send + Sync + 'static,
    ) -> Result<()> {
        let (systems, is_current) = bind(world)?;
        let phase = self.named_phase(clocks::Declaration::fixed(domain)?)?;
        let start = phase.entries.len();
        phase.entries.extend(systems.into_iter().map(Entry::new));
        phase.memberships.push(Membership {
            entries: start..phase.entries.len(),
            component,
            owners: world.entities.component_owners(component).to_vec(),
            hierarchy_source: world.entities.hierarchy_source().clone(),
            hierarchy_revision: world.entities.hierarchy_revision(),
            is_current,
            bind: Box::new(bind),
        });
        Ok(())
    }
    fn plan(&self) -> Result<&Plan> {
        self.compiled
            .get_or_init(|| Plan::compile(&self.phases).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
    pub fn validate(&self) -> Result<()> {
        self.plan().map(|_| ())?;
        self.validate_cross_clock_resource_writes()
    }
    fn validate_cross_clock_resource_writes(&self) -> Result<()> {
        let mut conflicts = Vec::new();
        for (i, left) in self.phases.iter().enumerate() {
            let Some(left_clock) = left.clock else {
                continue;
            };
            for right in self.phases.iter().skip(i + 1) {
                let Some(right_clock) = right.clock else {
                    continue;
                };
                if left_clock.name == right_clock.name {
                    continue;
                }
                for a in &left.entries {
                    for b in &right.entries {
                        for &wa in a.access.writes.iter() {
                            if let SimulationData::Resource(rx) = wa
                                && b.access.writes.contains(&SimulationData::Resource(rx))
                            {
                                conflicts.push(format!(
                                    "cross-clock write/write on {wa}: {}:{} <-> {}:{}",
                                    left_clock.name, a.access.name, right_clock.name, b.access.name
                                ));
                            }
                        }
                    }
                }
            }
        }
        anyhow::ensure!(
            conflicts.is_empty(),
            "cross-clock simulation resource write conflicts:\n{}",
            conflicts.join("\n")
        );
        Ok(())
    }
    /// Resolve the schedule report against a snapshot. Execution binds again at
    /// each substep boundary so it observes edits made by preceding systems.
    pub fn bind_transforms(&mut self, world: &World) -> Result<()> {
        for phase in &mut self.phases {
            phase.refresh_membership(world)?;
        }
        self.validate()?;
        let plan = self.compiled.get_mut().unwrap().as_mut().unwrap();
        plan.preview(&self.phases, world)
    }
    /// Report any write/write conflicts on shared components, resources, or whole-column domains
    /// (`World`, `LocalTransform`, `Mesh`) across distinct named clocks.
    pub fn cross_clock_write_conflicts(&self) -> Vec<String> {
        let mut conflicts = Vec::new();
        for (i, left) in self.phases.iter().enumerate() {
            let Some(left_clock) = left.clock else {
                continue;
            };
            for right in self.phases.iter().skip(i + 1) {
                let Some(right_clock) = right.clock else {
                    continue;
                };
                if left_clock.name == right_clock.name {
                    continue;
                }
                for a in &left.entries {
                    for b in &right.entries {
                        for &wa in a.access.writes.iter() {
                            for &wb in b.access.writes.iter() {
                                let conflict = match (wa, wb) {
                                    (SimulationData::World, _) | (_, SimulationData::World) => true,
                                    (
                                        SimulationData::LocalTransform,
                                        SimulationData::LocalTransform
                                        | SimulationData::LocalTransformsById,
                                    )
                                    | (
                                        SimulationData::LocalTransformsById,
                                        SimulationData::LocalTransform,
                                    )
                                    | (SimulationData::Mesh, SimulationData::Mesh) => true,
                                    (
                                        SimulationData::Component(x),
                                        SimulationData::Component(y),
                                    )
                                    | (SimulationData::Resource(x), SimulationData::Resource(y))
                                        if x == y =>
                                    {
                                        true
                                    }
                                    _ => false,
                                };
                                if conflict {
                                    conflicts.push(format!(
                                        "cross-clock write/write on {wa}: {}:{} <-> {}:{}",
                                        left_clock.name,
                                        a.access.name,
                                        right_clock.name,
                                        b.access.name
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        conflicts
    }

    /// Reject schedules where two distinct named clocks both declare writes to the same component or resource.
    pub fn validate_cross_clock_writes(&self) -> Result<()> {
        let conflicts = self.cross_clock_write_conflicts();
        anyhow::ensure!(
            conflicts.is_empty(),
            "cross-clock simulation write conflicts:\n{}",
            conflicts.join("\n")
        );
        Ok(())
    }

    pub fn stages(&self) -> impl Iterator<Item = (&[SystemAccessReport], u64)> {
        self.plan()
            .ok()
            .into_iter()
            .flat_map(|plan| &plan.reports(&self.phases).groups)
            .map(|(access, phase)| (access.as_slice(), self.phases[*phase].completed))
    }
    pub fn describe(&self) -> String {
        use fmt::Write;
        let plan = match self.plan() {
            Ok(p) => p,
            Err(e) => return format!("Invalid simulation schedule: {e}"),
        };
        let mut out = format!(
            "Simulation schedule: {} clock stages, {} batches",
            self.phases.len(),
            self.stages().count()
        );
        for (phase, (p, groups)) in self.phases.iter().zip(&plan.phases).enumerate() {
            let clock = p.fixed.as_ref().map_or_else(
                || format!("{} variable", p.clock.map_or("independent", |d| d.name)),
                |f| {
                    format!(
                        "{} fixed {:.6} s, max {}",
                        p.clock.map_or("independent", |d| d.name),
                        f.seconds,
                        f.max_steps
                    )
                },
            );
            for (level, (segment, g)) in groups
                .iter()
                .flat_map(|s| s.batches.iter().map(move |b| (s, b)))
                .enumerate()
            {
                let _ = write!(
                    out,
                    "\nclock stage {} · {clock} · batch {} · {} committed steps",
                    phase + 1,
                    level + 1,
                    p.completed
                );
                for (&i, a) in g.ids.iter().zip(&g.access) {
                    let order = &p.entries[i].order;
                    let _ = write!(
                        out,
                        "\n  {} [{}]: read {:?}, write {:?}",
                        a.name,
                        order.key.unwrap_or("unnamed"),
                        a.reads,
                        a.writes
                    );
                    if let Some(targets) = segment.bindings.get(&i) {
                        let _ = write!(
                            out,
                            "; local entities: {} read, {} write",
                            targets.reads.len(),
                            targets.writes.len()
                        );
                    } else if a.view().scoped() {
                        out.push_str("; local entities pending binding");
                    }
                    for key in &order.after {
                        let _ = write!(out, "\n    after {key}");
                    }
                }
                for reason in &g.hazards {
                    let _ = write!(out, "\n  stage boundary: {reason}");
                }
            }
        }
        for reason in &plan.reports(&self.phases).clock_hazards {
            let _ = write!(out, "\n  {reason}");
        }
        out
    }
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
        self.profile = TickProfile::default();
        self.system_profile.clear();
    }
    pub fn tick_profile(&self) -> Option<TickProfile> {
        self.profiling.then_some(self.profile)
    }
    /// Per-system evaluation times of the most recent tick while profiling is enabled.
    pub fn system_profile(&self) -> Option<&SystemProfile> {
        self.profiling.then_some(&self.system_profile)
    }
    /// True when this schedule contains at least one variable-rate frame phase
    /// (e.g., `WindSystem`, `DayNightSystem`, `SurfaceEffects`, `Players`, `Morphs`).
    pub fn has_frame_systems(&self) -> bool {
        self.phases
            .iter()
            .any(|p| p.fixed.is_none() && !p.entries.is_empty())
    }

    /// True when every fixed-step system registered in this schedule is natively handled by
    /// `PhysicsScene` (or explicitly replaced by a registered `PhysicsSimCallback` key).
    pub fn can_run_native_physics(&self, replaced_fixed_keys: &[&str]) -> bool {
        const BUILTIN_NATIVE_KEYS: &[&str] = &[
            "engine.physics.character_query",
            "engine.physics.linear_query",
            "engine.physics.world_query",
            "engine.character.body",
            "engine.character.proposed_motion",
            "engine.character.planar_control",
            "engine.motion.linear_body",
            "lab.physics.turntable",
        ];
        const BUILTIN_NATIVE_NAMES: &[&str] = &[
            "Rotating support drives",
            "Shared character collision BVH",
            "Linear body collision BVH",
            "Character mover",
            "Planar character input",
            "Linear motion",
        ];
        for phase in &self.phases {
            if phase.fixed.is_none() {
                continue;
            }
            for entry in &phase.entries {
                if let Some(key) = entry.order.key
                    && (BUILTIN_NATIVE_KEYS.contains(&key) || replaced_fixed_keys.contains(&key))
                {
                    continue;
                }
                let short = entry
                    .access
                    .name
                    .rsplit("::")
                    .next()
                    .unwrap_or(entry.access.name);
                if BUILTIN_NATIVE_NAMES.contains(&short) {
                    continue;
                }
                return false;
            }
        }
        true
    }

    /// Split out all fixed-step phases into a dedicated child [`Schedule`] (sharing services),
    /// keeping variable-rate frame/render phases on the Main Thread (`self`).
    pub fn extract_fixed_schedule(&mut self) -> Schedule {
        self.compiled.take();
        let mut frame_phases = Vec::new();
        let mut fixed_phases = Vec::new();
        for phase in std::mem::take(&mut self.phases) {
            if phase.fixed.is_some() {
                fixed_phases.push(phase);
            } else {
                frame_phases.push(phase);
            }
        }
        self.phases = frame_phases;
        Schedule {
            services: self.services.clone(),
            interrupted: false,
            profiling: self.profiling,
            profile: TickProfile::default(),
            system_profile: SystemProfile::new(),
            undo: undo::UndoArena::default(),
            phases: fixed_phases,
            fixed_owners: self.fixed_owners.clone(),
            compiled: OnceLock::new(),
        }
    }

    /// Re-merge previously extracted fixed-step phases back into `self` (on Lockstep switch).
    pub fn restore_fixed_schedule(&mut self, mut fixed: Schedule) {
        self.compiled.take();
        self.phases.append(&mut fixed.phases);
    }

    /// Advance ONLY variable-rate frame phases (`WindSystem`, `DayNightSystem`, `Effects`,
    /// `Players`, `Morphs`) on the Main Thread while `lab-physics` owns fixed-step physics.
    pub fn tick_frame_only(
        &mut self,
        world: &mut Arc<World>,
        dt: f32,
        pool: &ThreadPool,
    ) -> Result<()> {
        if !self.has_frame_systems() {
            return Ok(());
        }
        anyhow::ensure!(dt.is_finite() && dt >= 0., "invalid simulation time");
        self.validate()?;
        let end = world.time_seconds() + f64::from(dt);
        for phase in &mut self.phases {
            if phase.fixed.is_some() {
                continue;
            }
            if phase.clock.is_some_and(|c| world.is_clock_paused(c.name)) {
                continue;
            }
            phase.frame_due = Some(dt);
        }
        self.finish_tick(world, end, pool)
    }

    /// Advance ONLY fixed-step phases (used by `LegacyBridge` on `lab-physics`).
    pub fn tick_fixed_only(
        &mut self,
        world: &mut Arc<World>,
        dt: f32,
        pool: &ThreadPool,
    ) -> Result<()> {
        anyhow::ensure!(dt.is_finite() && dt >= 0., "invalid simulation time");
        self.validate()?;
        let end = world.time_seconds() + f64::from(dt);
        for phase in &mut self.phases {
            if phase.clock.is_some_and(|c| world.is_clock_paused(c.name)) {
                continue;
            }
            if let Some(f) = &mut phase.fixed {
                let elapsed = f.remainder + f64::from(dt);
                let (retained, dropped) = clocks::bounded_debt(elapsed, f.seconds, f.max_steps);
                f.remainder = retained;
                phase.dropped_seconds += dropped;
            }
        }
        self.finish_tick(world, end, pool)
    }

    pub fn tick(&mut self, world: &mut Arc<World>, dt: f32, pool: &ThreadPool) -> Result<()> {
        anyhow::ensure!(dt.is_finite() && dt >= 0., "invalid simulation time");
        self.validate()?;
        self.profile = TickProfile::default();
        self.system_profile.clear();
        if self.interrupted {
            self.finish_tick(world, world.time_seconds(), pool)?;
            if dt == 0. {
                return Ok(());
            }
        }
        let end = world.time_seconds() + f64::from(dt);
        for phase in &mut self.phases {
            if phase.clock.is_some_and(|c| world.is_clock_paused(c.name)) {
                continue;
            }
            if let Some(f) = &mut phase.fixed {
                let elapsed = f.remainder + f64::from(dt);
                let (retained, dropped) = clocks::bounded_debt(elapsed, f.seconds, f.max_steps);
                f.remainder = retained;
                phase.dropped_seconds += dropped;
            } else {
                phase.frame_due = Some(dt);
            }
        }
        self.finish_tick(world, end, pool)
    }

    fn finish_tick(&mut self, world: &mut Arc<World>, end: f64, pool: &ThreadPool) -> Result<()> {
        let result = self.dispatch_due(world, end, pool);
        if world.time_seconds() != end {
            Arc::make_mut(world).time_seconds = end;
        }
        for phase in &self.phases {
            if let Some(clock) = phase.clock {
                let next_alpha = phase
                    .fixed
                    .as_ref()
                    .map(|f| (f.remainder / f.seconds).clamp(0., 1.) as f32);
                let next_checkpoint = phase.checkpoint();
                let alpha_changed = world.clock_alpha.get(clock.name).copied() != next_alpha;
                let clock_changed = world.clocks.get(clock.name) != Some(&next_checkpoint);
                if alpha_changed || clock_changed {
                    let w = Arc::make_mut(world);
                    if let Some(alpha) = next_alpha {
                        w.clock_alpha.insert(clock.name, alpha);
                    } else {
                        w.clock_alpha.remove(clock.name);
                    }
                    if let Some(slot) = w.clocks.get_mut(clock.name) {
                        *slot = next_checkpoint;
                    } else {
                        w.clocks.insert(clock.name.to_owned(), next_checkpoint);
                    }
                }
            }
        }
        self.interrupted = result.is_err();
        result
    }

    fn dispatch_due(&mut self, world: &mut Arc<World>, end: f64, pool: &ThreadPool) -> Result<()> {
        let plan = self.compiled.get_mut().unwrap().as_mut().unwrap();
        plan.reports.take();
        let profile = &mut self.profile;
        let systems = &mut self.system_profile;
        let enabled = self.profiling;
        let mut last = 0.;
        while let Some((first, deadline)) = clocks::next_due(&self.phases, end) {
            // Equal deadlines execute in registration/dependency order even if rounded differently.
            last = deadline.max(last);
            if world.time_seconds() != last {
                Arc::make_mut(world).time_seconds = last;
            }
            let candidates = self.phases[first..]
                .iter()
                .take_while(|p| p.frame_due.is_some() && clocks::frame_candidate(p))
                .count();
            let wave = if candidates > 1 {
                timed(enabled.then_some(&mut profile.binding), || {
                    clocks::bind_frame_wave(
                        &self.phases[first..first + candidates],
                        &mut plan.phases[first..first + candidates],
                        world,
                    )
                })?
            } else {
                0
            };
            if wave > 1 {
                let phases = &mut self.phases[first..first + wave];
                let edits = timed(enabled.then_some(&mut profile.evaluate), || {
                    pool.install(|| {
                        phases
                            .par_iter()
                            .zip(&plan.phases[first..first + wave])
                            .map(|(phase, segments)| {
                                phase.entries[0].prepare(
                                    world,
                                    phase.frame_due.expect("pending frame"),
                                    segments[0].bindings.get(&0).map(Arc::as_ref),
                                )
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                })?;
                timed(enabled.then_some(&mut profile.commit), || {
                    for (phase, changes) in phases.iter_mut().zip(edits) {
                        for change in changes {
                            change.apply_timed(
                                Arc::make_mut(world),
                                None,
                                None,
                                enabled.then_some(&mut profile.counts),
                                None,
                            );
                        }
                        phase.frame_due = None;
                        phase.completed += 1;
                    }
                });
                continue;
            }
            let phase = &mut self.phases[first];
            let interval = phase
                .fixed
                .as_ref()
                .map(|f| f.seconds as f32)
                .or(phase.frame_due)
                .expect("due phase");
            timed(enabled.then_some(&mut profile.binding), || {
                phase.refresh_membership(world)
            })?;
            run_substep(
                phase,
                &mut plan.phases[first],
                &mut self.undo,
                world,
                interval,
                pool,
                enabled.then_some(Profiler {
                    profile: &mut *profile,
                    systems: &mut *systems,
                }),
            )?;
            if let Some(f) = &mut phase.fixed {
                f.remainder = (f.remainder - f.seconds).max(0.);
            }
            phase.frame_due = None;
            phase.completed += 1;
        }
        Ok(())
    }
}

struct Profiler<'a> {
    profile: &'a mut TickProfile,
    systems: &'a mut SystemProfile,
}

fn run_substep(
    phase: &Phase,
    segments: &mut [plan::Segment],
    undo: &mut undo::UndoArena,
    world: &mut Arc<World>,
    dt: f32,
    pool: &ThreadPool,
    mut profiler: Option<Profiler<'_>>,
) -> Result<()> {
    let enabled = profiler.is_some();
    let mut scratch = TickProfile::default();
    let profile = match &mut profiler {
        Some(p) => &mut *p.profile,
        None => &mut scratch,
    };
    let mut system_times: Vec<(usize, Duration, bool)> = Vec::new();
    let fixed_clock = phase
        .fixed
        .as_ref()
        .and_then(|_| phase.clock.map(|c| c.name));
    // Drop this clock's previous-substep samples into the reusable UndoArena buffer.
    if let Some(clock_name) = fixed_clock {
        undo.take_prior_history(world, clock_name);
    }
    let segment_count = segments.len();
    let result = pool.install(|| {
        for (index, segment) in segments.iter_mut().enumerate() {
            timed(enabled.then_some(&mut profile.binding), || {
                segment.bind(phase, world, None)
            })?;
            for (level, batch) in segment.batches.iter().enumerate() {
                let edits = timed(enabled.then_some(&mut profile.evaluate), || {
                    if batch.ids.len() == 1 {
                        let i = batch.ids[0];
                        let start = enabled.then(std::time::Instant::now);
                        let changes = phase.entries[i].prepare(
                            world,
                            dt,
                            segment.bindings.get(&i).map(Arc::as_ref),
                        )?;
                        Ok(vec![(changes, start.map(|s| s.elapsed()))])
                    } else {
                        batch
                            .ids
                            .par_iter()
                            .map(|&i| {
                                let start = enabled.then(std::time::Instant::now);
                                let changes = phase.entries[i].prepare(
                                    world,
                                    dt,
                                    segment.bindings.get(&i).map(Arc::as_ref),
                                )?;
                                Ok((changes, start.map(|s| s.elapsed())))
                            })
                            .collect::<Result<Vec<_>>>()
                    }
                })?;
                let more = index + 1 < segment_count || level + 1 < segment.batches.len();
                let mut capture = Duration::ZERO;
                timed(enabled.then_some(&mut profile.commit), || {
                    for (&i, (changes, elapsed)) in batch.ids.iter().zip(edits) {
                        if let Some(elapsed) = elapsed {
                            system_times.push((i, elapsed, false));
                        }
                        let start = enabled.then(std::time::Instant::now);
                        for change in changes {
                            change.apply_timed(
                                Arc::make_mut(world),
                                more.then_some(&mut *undo),
                                enabled.then_some(&mut capture),
                                enabled.then_some(&mut profile.counts),
                                fixed_clock,
                            );
                        }
                        if let Some(start) = start {
                            system_times.push((i, start.elapsed(), true));
                        }
                    }
                });
                profile.capture_undo += capture;
                profile.commit = profile.commit.saturating_sub(capture);
            }
        }
        Ok(())
    });
    if result.is_err() {
        timed(enabled.then_some(&mut profile.rollback), || {
            undo.rollback(Arc::make_mut(world));
            if let Some(clock_name) = fixed_clock {
                undo.restore_prior_history(world, clock_name);
            }
        });
    }
    undo.clear();
    if let Some(p) = profiler {
        for (i, elapsed, commit) in system_times {
            let entry = &phase.entries[i];
            let names = entry.profile_names.get_or_init(|| {
                let name = entry.access.name;
                [Arc::from(name), Arc::from(format!("{name} · commit"))]
            });
            *p.systems
                .entry(names[usize::from(commit)].clone())
                .or_default() += elapsed;
        }
    }
    result
}
