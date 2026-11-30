//! UAF (`AnimNext`) Trait & TraitStack definitions (`BaseTrait` + `StackedTrait`).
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
    /// XPBD secondary limb dynamics with torso/wall collision and twist preservation.
    PhysicalLimbs,
    /// Analytic Two-Bone foot locking and pelvis height adaptation.
    FootPlacement,
    /// Analytic Two-Bone reach and rail brace IK.
    HandIk,
}

fn default_one() -> f32 {
    1.
}
