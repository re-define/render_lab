//! UAF (`AnimNext`) Trait & TraitStack definitions (`BaseTrait` + `StackedTrait`).
use super::data_interface::SimLod;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Sample point inside a 1D UAF BlendSpace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlendSample1D {
    pub clip: String,
    pub position: f32,
    #[serde(default = "default_one")]
    pub speed: f32,
}

/// Foundational UAF `Base` trait (`ETraitMode::Base`) initiating a `PoseGraph` stack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "trait", rename_all = "snake_case", deny_unknown_fields)]
pub enum BaseTrait {
    /// Pass through the upstream PoseSearch / locomotion base pose.
    InputPose,
    /// Evaluate a single animation clip, optionally synchronized to a named `SyncGroup`.
    ClipPlayer {
        clip: String,
        #[serde(default = "default_one")]
        speed: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sync_group: Option<String>,
    },
    /// Continuous 1D BlendSpace driven by a DataInterface/Blackboard float parameter.
    BlendSpace1D {
        parameter: String,
        samples: Vec<BlendSample1D>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sync_group: Option<String>,
    },
}

/// Modular UAF `Additive` or `Override` decorator trait layered onto a `PoseGraph` stack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "trait", rename_all = "snake_case", deny_unknown_fields)]
pub enum StackedTrait {
    /// Masked rotation overlay (`ETraitMode::Override` / `Masked`).
    MaskedOverlay {
        clip: String,
        #[serde(default = "default_one")]
        speed: f32,
        #[serde(default = "default_one")]
        weight: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_param: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sync_group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window: Option<[f32; 4]>,
        mask: BTreeMap<String, f32>,
    },
    /// Masked 1D BlendSpace overlay driven by a DataInterface parameter.
    BlendSpaceOverlay {
        parameter: String,
        samples: Vec<BlendSample1D>,
        #[serde(default = "default_one")]
        weight: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_param: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sync_group: Option<String>,
        mask: BTreeMap<String, f32>,
    },
    /// Local-space additive delta (`ETraitMode::Additive`: `base * (q_ref^-1 * q_anim)^w`).
    AdditiveLayer {
        clip: String,
        #[serde(default)]
        reference_frame: usize,
        #[serde(default = "default_one")]
        speed: f32,
        #[serde(default = "default_one")]
        weight: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_param: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sync_group: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        mask: BTreeMap<String, f32>,
    },
    /// Named runtime injection hook (`AnimNextInjectionSite`).
    InjectionSite { slot: String },
    /// C1-continuous inertialization damper across pose cuts / LOD promotions.
    Inertialize,
    /// Host-registered procedural pose operator (IK, physics, look-at, …) evaluated in stack
    /// order. It runs while the actor's `SimLod` is at or finer than `max_lod`.
    Procedural {
        node: String,
        #[serde(default)]
        max_lod: SimLod,
    },
    /// Absence of this host extension is permitted, including on restore without its plugin.
    OptionalProcedural {
        node: String,
        #[serde(default)]
        max_lod: SimLod,
    },
    /// Shorthand for `Procedural { node: "physical_limbs", max_lod: Full }`.
    PhysicalLimbs,
    /// Shorthand for `Procedural { node: "foot_placement", max_lod: Medium }`.
    FootPlacement,
    /// Shorthand for `Procedural { node: "hand_ik", max_lod: Full }`.
    HandIk,
    /// Shorthand for `Procedural { node: "motion_warp", max_lod: Full }`.
    MotionWarp,
}

impl StackedTrait {
    /// The procedural node name and LOD policy, for built-in shorthands and explicit nodes.
    pub fn procedural(&self) -> Option<(&str, SimLod)> {
        match self {
            Self::Procedural { node, max_lod } | Self::OptionalProcedural { node, max_lod } => {
                Some((node.as_str(), *max_lod))
            }
            Self::PhysicalLimbs => Some((PHYSICAL_LIMBS, SimLod::Full)),
            Self::FootPlacement => Some((FOOT_PLACEMENT, SimLod::Medium)),
            Self::HandIk => Some((HAND_IK, SimLod::Full)),
            Self::MotionWarp => Some((MOTION_WARP, SimLod::Full)),
            _ => None,
        }
    }
}

pub const PHYSICAL_LIMBS: &str = "physical_limbs";
pub const FOOT_PLACEMENT: &str = "foot_placement";
pub const HAND_IK: &str = "hand_ik";
pub const MOTION_WARP: &str = "motion_warp";

fn default_one() -> f32 {
    1.
}
