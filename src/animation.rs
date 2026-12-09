//! Unreal Animation Framework (`UAF` / `AnimNext`) aligned data-oriented animation architecture:
//! - `TransformTRS` decomposed joint transforms with uniform-scale fast-path FK,
//! - Strongly-typed `MoverDataInterface`, `ParameterBag` blackboards, and `SimLod` tiers,
//! - `SyncGroupTable` (`IGroupSynchronization`) leader/follower phase synchronization,
//! - Composable `PoseGraph` (`BaseTrait` + `StackedTrait`) and `InjectionSite` dynamic hooks,
//! - Two-phase `IUpdate` (`PoseProgram::update`) -> `EvaluationPlan` -> `IEvaluate` virtual machine.
pub mod data_interface;
pub mod graph;
pub mod ik;
pub mod inertialize;
pub mod physical;
pub mod playback;
pub mod pose;
pub mod rig;
pub mod runtime;
mod sampling;
pub mod sync;
pub mod traits;
pub mod vm;
pub mod warping;

pub use data_interface::{
    InjectedPose, MoverDataInterface, ParamValue, ParameterBag, SIM_LOD_CONFIG, SimLod,
    SimLodConfig,
};
pub use graph::{
    AdditiveLayer, CompiledSample1D, LayerSource, Operation, PoseGraph, PoseProgram, RotationLayer,
};
pub use ik::{FootAnchor, FootPlacement, FootPlacementConfig, FootSample};
pub use inertialize::{InertialOffset, InertialState, rotation_difference};
pub use physical::{ChainSpec, PhysicalChains, PhysicalLimbs};
pub use pose::TransformTRS;
pub use rig::{
    ChannelBasis, FingerOverride, HumanoidRig, HumanoidSemantics, PalmMarker, PoseScratch, RigMap,
    RigPose, SkeletonRig, children_map,
};
pub use runtime::{
    ActorPoseOutput, CoreHumanoidHooks, EvalScratch, POSE_GRAPH_ASSET, PoseGraphCache,
    PoseOutputBatch, RootMotionFeedback, UAF_POSE_GRAPH_ACTOR, UafActorEvaluator, UafAsyncMetrics,
    UafAsyncRuntime, UafEvalContext, UafPoseGraphActor,
};
pub use sync::SyncGroupTable;
pub use traits::{
    BaseTrait, BlendSample1D, FOOT_PLACEMENT, HAND_IK, MOTION_WARP, PHYSICAL_LIMBS, StackedTrait,
};
pub use vm::{
    AdditiveTask, EvalTask, EvaluationPlan, LayerPhases, PROCEDURAL_REGISTRY, PoseOperator,
    ProceduralContext, ProceduralRegistry, ResolvedSource, SampleCache, SamplePair, UpdateContext,
    apply_additive_rotations, apply_masked_rotations, blend_rotation_layers,
    sample_resolved_rotation,
};
pub use warping::{
    MotionWarpSolver, MotionWarpState, WARP_STATE, WarpMode, WarpStepResult, WarpTarget, WarpWindow,
};
