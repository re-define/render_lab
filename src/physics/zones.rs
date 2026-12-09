//! Spatial physics zones such as low-gravity / custom-gravity fields backed by `BoxSurface::Sensor`.

use crate::{
    physics::{Capsule, CollisionWorld, QueryFilter},
    scene::{Id, World},
};
use anyhow::{Result, ensure};
use glam::Vec3;
use serde::{Deserialize, Serialize};

pub use crate::scene::keys::GRAVITY_VOLUME;

/// Spatial gravity modifier attached to an entity carrying a `BoxCollider` with
/// `BoxSurface::Sensor`. Applies to `CharacterBody`, dynamic `LinearBody`, and articulated limbs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GravityVolume {
    /// Multiplier on baseline gravity magnitude (`0.25` = lunar low-G, `0.0` = zero-G).
    pub gravity_scale: f32,
    /// Optional explicit acceleration vector in world/parent space (m/s²).
    /// When `Some`, supersedes `gravity_scale` along `-Y`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gravity_override: Option<Vec3>,
    /// Linear viscous air drag coefficient (`1/s`) applied while inside the volume.
    pub air_drag: f32,
    /// Optional override for character `air_control` (`0.0..=1.0`) while inside the volume.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub air_control_override: Option<f32>,
    /// Multiplier applied to `CharacterBody::jump_impulse` when launching inside the volume.
    pub jump_impulse_scale: f32,
    /// Higher priority wins when multiple volumes overlap (ties broken by entity `Id`).
    pub priority: i32,
}

impl Default for GravityVolume {
    fn default() -> Self {
        Self {
            gravity_scale: 1.0,
            gravity_override: None,
            air_drag: 0.0,
            air_control_override: None,
            jump_impulse_scale: 1.0,
            priority: 0,
        }
    }
}

impl GravityVolume {
    /// Convenience constructor for an isotropic low-gravity / scaled-gravity zone.
    pub fn scaled(gravity_scale: f32) -> Self {
        Self {
            gravity_scale,
            ..Self::default()
        }
    }

    pub fn validate(self) -> Result<()> {
        ensure!(
            self.gravity_scale.is_finite() && (-10.0..=10.0).contains(&self.gravity_scale),
            "invalid gravity_scale {}",
            self.gravity_scale
        );
        if let Some(g) = self.gravity_override {
            ensure!(
                g.is_finite() && g.length() <= 200.0,
                "invalid gravity_override {g:?}"
            );
        }
        ensure!(
            self.air_drag.is_finite() && (0.0..=20.0).contains(&self.air_drag),
            "invalid air_drag {}",
            self.air_drag
        );
        if let Some(ac) = self.air_control_override {
            ensure!(
                ac.is_finite() && (0.0..=1.0).contains(&ac),
                "invalid air_control_override {ac}"
            );
        }
        ensure!(
            self.jump_impulse_scale.is_finite() && (0.0..=5.0).contains(&self.jump_impulse_scale),
            "invalid jump_impulse_scale {}",
            self.jump_impulse_scale
        );
        Ok(())
    }
}

/// Resolved effective gravity and aerial modifiers at a specific spatial sample.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GravitySample {
    pub acceleration: Vec3,
    pub gravity_scale: f32,
    pub air_drag: f32,
    pub air_control_override: Option<f32>,
    pub jump_impulse_scale: f32,
    pub volume: Option<Id>,
}

impl GravitySample {
    pub fn baseline(base_acceleration: Vec3) -> Self {
        Self {
            acceleration: base_acceleration,
            gravity_scale: 1.0,
            air_drag: 0.0,
            air_control_override: None,
            jump_impulse_scale: 1.0,
            volume: None,
        }
    }

    /// Downward gravity magnitude along `-Y` (clamped `>= 0` for scalar character equations).
    pub fn downward_magnitude(self) -> f32 {
        (-self.acceleration.y).max(0.0)
    }
}

/// Generic volume lookup variant compatible with both `&World` and `&SystemContext`.
pub fn sample_gravity_with(
    query: &CollisionWorld,
    capsule: Capsule,
    world_sole: Vec3,
    base_acceleration: Vec3,
    layers: u32,
    lookup: impl Fn(Id) -> Option<GravityVolume>,
) -> GravitySample {
    let hits = query.overlap_capsule(
        capsule,
        world_sole,
        QueryFilter {
            layers,
            exclude: None,
            sensors: true,
            solids: false,
        },
    );
    let mut best: Option<(i32, Id, GravityVolume)> = None;
    for hit in hits {
        let Some(vol) = lookup(hit.entity) else {
            continue;
        };
        let wins = match best {
            None => true,
            Some((prio, id, _)) => (vol.priority, hit.entity) > (prio, id),
        };
        if wins {
            best = Some((vol.priority, hit.entity, vol));
        }
    }
    let Some((_, id, vol)) = best else {
        return GravitySample::baseline(base_acceleration);
    };
    let base_len = base_acceleration.length();
    let acceleration = vol
        .gravity_override
        .unwrap_or(base_acceleration * vol.gravity_scale);
    let gravity_scale = if vol.gravity_override.is_some() && base_len > 1e-4 {
        acceleration.length() / base_len
    } else {
        vol.gravity_scale
    };
    GravitySample {
        acceleration,
        gravity_scale,
        air_drag: vol.air_drag,
        air_control_override: vol.air_control_override,
        jump_impulse_scale: vol.jump_impulse_scale,
        volume: Some(id),
    }
}

/// Generic point/sphere gravity query compatible with `&SystemContext`.
pub fn sample_gravity_point_with(
    query: &CollisionWorld,
    world_center: Vec3,
    radius: f32,
    base_acceleration: Vec3,
    layers: u32,
    lookup: impl Fn(Id) -> Option<GravityVolume>,
) -> GravitySample {
    let r = radius.max(0.05);
    let capsule = Capsule {
        radius: r,
        height: 2.0 * r,
        mask: layers,
    };
    sample_gravity_with(
        query,
        capsule,
        world_center - Vec3::Y * r,
        base_acceleration,
        layers,
        lookup,
    )
}

/// Query overlapping `GRAVITY_VOLUME` sensors for an upright capsule in world space.
pub fn sample_gravity_capsule(
    world: &World,
    query: &CollisionWorld,
    capsule: Capsule,
    world_sole: Vec3,
    base_acceleration: Vec3,
    layers: u32,
) -> GravitySample {
    if world.entities.component_owners(GRAVITY_VOLUME).is_empty() {
        return GravitySample::baseline(base_acceleration);
    }
    sample_gravity_with(
        query,
        capsule,
        world_sole,
        base_acceleration,
        layers,
        |id| {
            world
                .typed_component::<GravityVolume>(id, GRAVITY_VOLUME)
                .ok()
                .flatten()
                .map(|v| *v)
        },
    )
}

/// Query overlapping `GRAVITY_VOLUME` sensors at a point/sphere in world space (for rigid bodies).
pub fn sample_gravity_point(
    world: &World,
    query: &CollisionWorld,
    world_center: Vec3,
    radius: f32,
    base_acceleration: Vec3,
    layers: u32,
) -> GravitySample {
    let r = radius.max(0.05);
    let capsule = Capsule {
        radius: r,
        height: 2.0 * r,
        mask: layers,
    };
    sample_gravity_capsule(
        world,
        query,
        capsule,
        world_center - Vec3::Y * r,
        base_acceleration,
        layers,
    )
}

impl World {
    /// Attach a [`GravityVolume`] to an entity (typically carrying a `BoxSurface::Sensor` collider).
    pub fn set_gravity_volume(&mut self, id: Id, volume: GravityVolume) -> Result<()> {
        crate::physics::register_scene_hooks();
        volume.validate()?;
        anyhow::ensure!(self.entities.contains_key(&id), "missing entity {id}");
        self.set_typed_component(id, GRAVITY_VOLUME, volume);
        Ok(())
    }

    pub fn gravity_volume(&self, id: Id) -> Result<Option<GravityVolume>> {
        Ok(self
            .typed_component::<GravityVolume>(id, GRAVITY_VOLUME)?
            .map(|v| *v))
    }
}
