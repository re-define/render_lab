//! Shared UAF `PoseGraph` asset cache, operator validation, and per-worker evaluation scratch.
use crate::{
    animation::{
        EvaluationPlan, FOOT_PLACEMENT, HAND_IK, PHYSICAL_LIMBS, PROCEDURAL_REGISTRY, PoseGraph,
        PoseProgram, PoseScratch, ProceduralRegistry, SampleCache, SyncGroupTable,
    },
    scene::{Entity, Id, World},
};
use anyhow::{Context, Result};
use glam::Mat4;
use std::{collections::BTreeMap, ops::Range, sync::Arc};

/// Component key storing a shareable UAF [`PoseGraph`] asset on a scene entity.
pub const POSE_GRAPH_ASSET: &str = "lab.animation.pose_graph.asset";

/// Validate every required procedural operator referenced by `program` against the built-in
/// UAF operators and any custom [`ProceduralRegistry`] installed on `world`.
pub fn validate_operators(world: &World, program: &PoseProgram) -> Result<()> {
    let registry = world
        .simulation_resources
        .get(PROCEDURAL_REGISTRY)
        .and_then(|r| r.downcast_ref::<ProceduralRegistry>());
    program.validate_procedural(|name| {
        matches!(name, FOOT_PLACEMENT | HAND_IK | PHYSICAL_LIMBS)
            || registry.is_some_and(|r| r.get(name).is_some())
    })
}

/// Reuse an existing identical [`PoseGraph`] asset entity in `world`, or spawn a new one.
pub fn find_or_spawn_asset(world: &mut World, name: &str, graph: PoseGraph) -> Result<Id> {
    for &asset in world.entities.component_owners(POSE_GRAPH_ASSET) {
        if world
            .typed_component::<PoseGraph>(asset, POSE_GRAPH_ASSET)?
            .is_some_and(|g| *g == graph)
        {
            return Ok(asset);
        }
    }
    let asset = world.spawn(Entity {
        name: name.into(),
        ..Default::default()
    });
    world.set_typed_component(asset, POSE_GRAPH_ASSET, graph);
    Ok(asset)
}

/// Compiles and caches shared UAF [`PoseProgram`] assets against any channel/clip schema,
/// automatically invalidating whenever [`POSE_GRAPH_ASSET`] bindings or hierarchy topology change.
pub struct PoseGraphCache {
    default: Arc<PoseProgram>,
    assets: BTreeMap<Id, Arc<PoseProgram>>,
    version: Option<(Arc<()>, u64, u64)>,
}

impl PoseGraphCache {
    pub fn new(
        default_graph: &PoseGraph,
        channels: &[String],
        clips: &[(Range<usize>, String)],
    ) -> Result<Self> {
        Ok(Self {
            default: Arc::new(default_graph.compile(channels, clips)?),
            assets: BTreeMap::new(),
            version: None,
        })
    }

    pub fn refresh(&mut self, world: &World) {
        let generation = world.binding_version(POSE_GRAPH_ASSET);
        let topology = world.entities.hierarchy_revision();
        if self.version.as_ref().is_none_or(|(src, v, h)| {
            *v != generation
                || *h != topology
                || !Arc::ptr_eq(src, world.entities.hierarchy_source())
        }) {
            self.assets.clear();
            self.version = Some((
                world.entities.hierarchy_source().clone(),
                generation,
                topology,
            ));
        }
    }

    pub fn resolve(
        &mut self,
        world: &World,
        id: Option<Id>,
        channels: &[String],
        clips: &[(Range<usize>, String)],
    ) -> Result<Arc<PoseProgram>> {
        let Some(id) = id else {
            return Ok(self.default.clone());
        };
        if let Some(program) = self.assets.get(&id) {
            return Ok(program.clone());
        }
        let graph = world
            .typed_component::<PoseGraph>(id, POSE_GRAPH_ASSET)?
            .with_context(|| format!("missing pose graph asset {id}"))?;
        let program = Arc::new(
            graph
                .compile(channels, clips)
                .with_context(|| format!("bind pose graph asset {id}"))?,
        );
        validate_operators(world, &program)?;
        self.assets.insert(id, program.clone());
        Ok(program)
    }
}

/// Reusable per-worker scratch buffers for zero-allocation parallel UAF pose evaluation.
#[derive(Default)]
pub struct EvalScratch {
    pub pose: PoseScratch,
    pub clips: SampleCache,
    pub plan: EvaluationPlan,
    pub sync: SyncGroupTable,
    pub solid_boxes: Vec<Mat4>,
}
