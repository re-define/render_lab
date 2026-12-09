//! Strongly-typed UAF Data Interfaces, public parameter blackboards, and runtime injection payloads.
use crate::physics::{ActorKinematicSnapshot, SupportFace};
use anyhow::{Result, ensure};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

/// Simulation fidelity tier used by UAF `IUpdate` and character solvers to scale crowd CPU cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimLod {
    /// Highest search cadence and all authored pose tasks, including enabled IK and secondary limbs.
    #[default]
    Full,
    /// Reduced search cadence; procedural nodes run up to their authored LOD limit.
    Medium,
    /// Distant crowd: reduced search and pose layers; root simulation and pose publication continue.
    Coarse,
}

pub const SIM_LOD_CONFIG: &str = "engine.animation.sim_lod";

/// Shared simulation resource updated from the primary camera and focused actor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimLodConfig {
    pub enabled: bool,
    pub camera_eye: Vec3,
    pub focused_actor: Option<u64>,
    pub full_distance: f32,
    pub medium_distance: f32,
}

impl Default for SimLodConfig {
    fn default() -> Self {
        let animation = crate::config::simulation::animation();
        Self {
            enabled: animation.simulation_lod_enabled,
            camera_eye: Vec3::ZERO,
            focused_actor: None,
            full_distance: animation.full_distance_m,
            medium_distance: animation.medium_distance_m,
        }
    }
}

impl SimLodConfig {
    pub fn classify(&self, actor_id: u64, world_pos: Vec3) -> SimLod {
        if !self.enabled || self.focused_actor == Some(actor_id) {
            return SimLod::Full;
        }
        let dist_sq = world_pos.distance_squared(self.camera_eye);
        if dist_sq <= self.full_distance * self.full_distance {
            SimLod::Full
        } else if dist_sq <= self.medium_distance * self.medium_distance {
            SimLod::Medium
        } else {
            SimLod::Coarse
        }
    }
}

/// Public parameter value exposed on a UAF `PoseGraph` blackboard.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ParamValue {
    Float(f32),
    Bool(bool),
}

impl ParamValue {
    pub fn validate(self) -> Result<()> {
        if let Self::Float(v) = self {
            ensure!(v.is_finite(), "non-finite float animation parameter");
        }
        Ok(())
    }

    pub fn as_float(self) -> f32 {
        match self {
            Self::Float(v) => v,
            Self::Bool(b) => {
                if b {
                    1.
                } else {
                    0.
                }
            }
        }
    }
}

/// Per-instance parameter overrides merged over a graph's authored defaults.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ParameterBag {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, ParamValue>,
}

impl ParameterBag {
    pub fn validate(&self) -> Result<()> {
        for v in self.values.values() {
            v.validate()?;
        }
        Ok(())
    }

    pub fn set_float(&mut self, name: impl Into<String>, value: f32) -> Result<()> {
        ensure!(value.is_finite(), "non-finite animation float parameter");
        self.values.insert(name.into(), ParamValue::Float(value));
        Ok(())
    }

    pub fn set_bool(&mut self, name: impl Into<String>, value: bool) {
        self.values.insert(name.into(), ParamValue::Bool(value));
    }

    pub fn float(&self, name: &str, defaults: &BTreeMap<String, ParamValue>) -> Option<f32> {
        self.values
            .get(name)
            .or_else(|| defaults.get(name))
            .copied()
            .map(ParamValue::as_float)
    }
}

/// Strongly-typed UAF Data Interface (`AnimNextMoverDataInterface` equivalent) bridging Mover state into UAF.
#[derive(Clone)]
pub struct MoverDataInterface {
    pub planar_velocity: Vec2,
    pub planar_speed: f32,
    pub vertical_velocity: f32,
    pub yaw_rate: f32,
    pub grounded: bool,
    pub flight_time: f32,
    pub landing_eta: Option<f32>,
    pub landing_impulse: f32,
    pub gravity: Vec3,
    pub gravity_scale: f32,
    pub active_mode: u32,
    pub blocking_normal: Option<Vec3>,
    pub surfaces: Arc<[SupportFace]>,
    pub sim_lod: SimLod,
}

impl Default for MoverDataInterface {
    fn default() -> Self {
        Self {
            planar_velocity: Vec2::ZERO,
            planar_speed: 0.,
            vertical_velocity: 0.,
            yaw_rate: 0.,
            grounded: true,
            flight_time: 0.,
            landing_eta: None,
            landing_impulse: 0.,
            gravity: Vec3::NEG_Y * 9.81,
            gravity_scale: 1.,
            active_mode: 0,
            blocking_normal: None,
            surfaces: Arc::default(),
            sim_lod: SimLod::Full,
        }
    }
}

impl MoverDataInterface {
    /// Construct a read-only UAF Data Interface directly from a wait-free [`ActorKinematicSnapshot`]
    /// produced by the dedicated `lab-physics` thread (zero `&World` borrow).
    pub fn from_physics_snapshot(
        actor: &ActorKinematicSnapshot,
        facing_yaw: f32,
        yaw_rate: f32,
        sim_lod: SimLod,
    ) -> Self {
        let (sin_y, cos_y) = facing_yaw.sin_cos();
        let forward = Vec2::new(-sin_y, -cos_y);
        let right = Vec2::new(cos_y, -sin_y);
        let vel_xz = Vec2::new(actor.velocity.x, actor.velocity.z);
        Self {
            planar_velocity: Vec2::new(vel_xz.dot(right), vel_xz.dot(forward)),
            planar_speed: vel_xz.length(),
            vertical_velocity: actor.velocity.y,
            yaw_rate,
            grounded: actor.grounded,
            flight_time: actor.flight_time,
            landing_eta: actor.landing_eta,
            landing_impulse: actor.landing_impulse,
            gravity: actor.gravity,
            gravity_scale: actor.gravity_scale,
            active_mode: actor.active_mode.unwrap_or(0),
            blocking_normal: actor.blocking_normal,
            surfaces: actor.surfaces.clone(),
            sim_lod,
        }
    }

    /// Built-in on-demand parameters exposed automatically to UAF `BlendSpace1D` and layer weights.
    pub fn builtin_float(&self, name: &str) -> Option<f32> {
        match name {
            "mover.speed" | "speed" => Some(self.planar_speed),
            "mover.forward_speed" => Some(self.planar_velocity.y),
            "mover.side_speed" => Some(self.planar_velocity.x),
            "mover.vertical_velocity" => Some(self.vertical_velocity),
            "mover.yaw_rate" => Some(self.yaw_rate),
            "mover.grounded" => Some(if self.grounded { 1. } else { 0. }),
            "mover.airborne" => Some(if self.grounded { 0. } else { 1. }),
            "mover.flight_time" => Some(self.flight_time),
            "mover.landing_eta" => Some(self.landing_eta.unwrap_or(0.)),
            "mover.landing_impulse" => Some(self.landing_impulse),
            "mover.gravity_scale" => Some(self.gravity_scale),
            "mover.mode" => Some(self.active_mode as f32),
            _ => None,
        }
    }
}

/// Dynamic payload injected into a named `InjectionSite` slot on a UAF graph at runtime.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InjectedPose {
    /// Masked rotation overlay from a clip in the active pose bank.
    MaskedClip {
        clip: String,
        #[serde(default = "default_one")]
        speed: f32,
        #[serde(default = "default_one")]
        weight: f32,
        mask: BTreeMap<String, f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sync_group: Option<String>,
    },
    /// Additive clip delta (`anim * ref_frame^-1`) layered onto matching channels.
    AdditiveClip {
        clip: String,
        #[serde(default)]
        reference_frame: usize,
        #[serde(default = "default_one")]
        speed: f32,
        #[serde(default = "default_one")]
        weight: f32,
        #[serde(default)]
        mask: BTreeMap<String, f32>,
    },
}

fn default_one() -> f32 {
    1.
}
