//! Core Unreal Animation Framework (`UAF`) runtime host.
//!
//! Promotes the generic pose-graph cache, two-phase `IUpdate -> EvaluationPlan -> IEvaluate`
//! bytecode evaluator, critically-damped locomotion trajectory integrator, PCA KD-tree Motion
//! Matching search index, `PhysicalLimbs` authoring helpers, and standalone `UafPoseGraphActor`
//! simulation system into core `crate::animation`, keeping character-specific assets and courses
//! thin inside `experiments/`.
pub mod async_eval;
pub mod evaluator;
pub mod locomotion;
pub mod physical_limbs;
pub mod pose_graph;
pub mod search;

pub use async_eval::{
    ActorPoseOutput, CoreHumanoidHooks, PoseOutputBatch, RootMotionFeedback, UafActorEvaluator,
    UafAsyncMetrics, UafAsyncRuntime, UafEvalContext,
};
pub use evaluator::{
    UAF_POSE_GRAPH_ACTOR, UafEvalOutcome, UafPoseGraphActor, UafProceduralHooks,
    apply_lod_transition, execute_evaluation_plan, register_pose_graph_actors,
};
pub use locomotion::{LocomotionRates, ObservedMotion, Travel, travel};
pub use physical_limbs::{configure_physical_limbs, describe_physical_limbs, edit_physical_limbs};
pub use pose_graph::{
    EvalScratch, POSE_GRAPH_ASSET, PoseGraphCache, find_or_spawn_asset, validate_operators,
};
pub use search::{
    CandidateClass, Feature, MotionSearchIndex, SearchHit, SearchMode, read_cooked_tree,
    source_key_hash,
};

use crate::scene::World;
use anyhow::Result;

/// Hydrate core UAF `PoseGraph` and `UafPoseGraphActor` components when restoring a world.
pub fn hydrate(world: &mut World) -> Result<()> {
    world.hydrate_components::<crate::animation::PoseGraph>(POSE_GRAPH_ASSET)?;
    world.hydrate_components::<UafPoseGraphActor>(UAF_POSE_GRAPH_ACTOR)?;
    Ok(())
}
