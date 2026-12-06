//! Serializable GPU particle emitter configuration, presets, and ECS snapshot extraction.

use crate::{
    render::{SnapshotComponent, SnapshotContext, SnapshotValue},
    scene::Id,
};
use anyhow::{Result, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Entity component key attaching a GPU compute particle emitter to any ECS entity.
pub const PARTICLE_EMITTER: &str = "engine.particles.emitter";

pub const MIN_PARTICLE_CAPACITY: u32 = 64;
pub const MAX_PARTICLE_CAPACITY: u32 = 262_144;
pub const DEFAULT_PARTICLE_CAPACITY: u32 = 8_192;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParticlePreset {
    #[default]
    Fireflies,
    Sparks,
    Embers,
    Snow,
    Fountain,
    Custom,
}

impl ParticlePreset {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "fireflies" => Some(Self::Fireflies),
            "sparks" => Some(Self::Sparks),
            "embers" => Some(Self::Embers),
            "snow" => Some(Self::Snow),
            "fountain" => Some(Self::Fountain),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum EmitterShape {
    Point,
    Sphere { radius: f32 },
    Box { half_extents: [f32; 3] },
    Cone { radius: f32, angle_deg: f32 },
}

impl Default for EmitterShape {
    fn default() -> Self {
        Self::Sphere { radius: 1.5 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParticleBlend {
    #[default]
    Additive,
    Alpha,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleEmitter {
    pub enabled: bool,
    pub preset: ParticlePreset,
    pub shape: EmitterShape,
    pub blend: ParticleBlend,
    pub max_particles: u32,
    pub emit_rate: f32,
    pub burst: u32,
    pub burst_revision: u64,
    pub reset_revision: u64,
    pub lifetime: [f32; 2],
    pub speed: [f32; 2],
    pub direction: [f32; 3],
    pub spread: f32,
    pub gravity: [f32; 3],
    pub drag: f32,
    pub turbulence_strength: f32,
    pub turbulence_frequency: f32,
    pub wind_scale: f32,
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub size_start: f32,
    pub size_end: f32,
    pub velocity_stretch: f32,
    pub soft_depth_fade: f32,
    pub depth_collision: bool,
    pub bounce: f32,
    /// Optional fixed simulation delta-time override (seconds). When `<= 0`, uses frame step.
    pub fixed_dt: f32,
}

impl Default for ParticleEmitter {
    fn default() -> Self {
        Self::from_preset(ParticlePreset::Fireflies)
    }
}

impl ParticleEmitter {
    pub fn from_preset(preset: ParticlePreset) -> Self {
        match preset {
            ParticlePreset::Fireflies | ParticlePreset::Custom => Self {
                enabled: true,
                preset,
                shape: EmitterShape::Box {
                    half_extents: [6.0, 2.2, 6.0],
                },
                blend: ParticleBlend::Additive,
                max_particles: DEFAULT_PARTICLE_CAPACITY,
                emit_rate: 180.0,
                burst: 0,
                burst_revision: 0,
                reset_revision: 0,
                lifetime: [2.5, 5.5],
                speed: [0.15, 0.55],
                direction: [0.0, 1.0, 0.0],
                spread: std::f32::consts::PI,
                gravity: [0.0, 0.08, 0.0],
                drag: 0.35,
                turbulence_strength: 1.6,
                turbulence_frequency: 0.45,
                wind_scale: 0.2,
                color_start: [2.4, 2.9, 0.65, 0.95],
                color_end: [0.8, 1.8, 0.25, 0.0],
                size_start: 0.065,
                size_end: 0.025,
                velocity_stretch: 0.0,
                soft_depth_fade: 0.35,
                depth_collision: false,
                bounce: 0.4,
                fixed_dt: 0.0,
            },
            ParticlePreset::Sparks => Self {
                enabled: true,
                preset,
                shape: EmitterShape::Sphere { radius: 0.12 },
                blend: ParticleBlend::Additive,
                max_particles: 16_384,
                emit_rate: 900.0,
                burst: 0,
                burst_revision: 0,
                reset_revision: 0,
                lifetime: [0.6, 1.8],
                speed: [3.2, 7.5],
                direction: [0.0, 1.0, 0.0],
                spread: 0.85,
                gravity: [0.0, -9.81, 0.0],
                drag: 0.4,
                turbulence_strength: 1.8,
                turbulence_frequency: 0.9,
                wind_scale: 0.15,
                color_start: [6.0, 2.6, 0.55, 1.0],
                color_end: [2.2, 0.35, 0.05, 0.0],
                size_start: 0.035,
                size_end: 0.012,
                velocity_stretch: 2.2,
                soft_depth_fade: 0.15,
                depth_collision: true,
                bounce: 0.58,
                fixed_dt: 0.0,
            },
            ParticlePreset::Embers => Self {
                enabled: true,
                preset,
                shape: EmitterShape::Cone {
                    radius: 0.65,
                    angle_deg: 25.0,
                },
                blend: ParticleBlend::Additive,
                max_particles: 12_288,
                emit_rate: 420.0,
                burst: 0,
                burst_revision: 0,
                reset_revision: 0,
                lifetime: [1.5, 4.0],
                speed: [0.8, 2.4],
                direction: [0.0, 1.0, 0.0],
                spread: 0.45,
                gravity: [0.0, 0.65, 0.0],
                drag: 0.25,
                turbulence_strength: 2.8,
                turbulence_frequency: 0.75,
                wind_scale: 0.45,
                color_start: [5.0, 1.4, 0.25, 1.0],
                color_end: [1.1, 0.15, 0.03, 0.0],
                size_start: 0.05,
                size_end: 0.015,
                velocity_stretch: 0.6,
                soft_depth_fade: 0.25,
                depth_collision: false,
                bounce: 0.3,
                fixed_dt: 0.0,
            },
            ParticlePreset::Snow => Self {
                enabled: true,
                preset,
                shape: EmitterShape::Box {
                    half_extents: [14.0, 1.5, 14.0],
                },
                blend: ParticleBlend::Alpha,
                max_particles: 32_768,
                emit_rate: 1600.0,
                burst: 0,
                burst_revision: 0,
                reset_revision: 0,
                lifetime: [4.5, 8.0],
                speed: [0.2, 0.6],
                direction: [0.0, -1.0, 0.0],
                spread: 0.35,
                gravity: [0.0, -0.85, 0.0],
                drag: 0.8,
                turbulence_strength: 1.4,
                turbulence_frequency: 0.35,
                wind_scale: 0.85,
                color_start: [1.25, 1.35, 1.55, 0.85],
                color_end: [1.0, 1.15, 1.35, 0.0],
                size_start: 0.045,
                size_end: 0.03,
                velocity_stretch: 0.0,
                soft_depth_fade: 0.4,
                depth_collision: true,
                bounce: 0.05,
                fixed_dt: 0.0,
            },
            ParticlePreset::Fountain => Self {
                enabled: true,
                preset,
                shape: EmitterShape::Cone {
                    radius: 0.18,
                    angle_deg: 16.0,
                },
                blend: ParticleBlend::Additive,
                max_particles: 24_576,
                emit_rate: 1400.0,
                burst: 0,
                burst_revision: 0,
                reset_revision: 0,
                lifetime: [1.2, 2.4],
                speed: [4.8, 6.6],
                direction: [0.0, 1.0, 0.0],
                spread: 0.28,
                gravity: [0.0, -9.81, 0.0],
                drag: 0.15,
                turbulence_strength: 0.6,
                turbulence_frequency: 0.8,
                wind_scale: 0.2,
                color_start: [0.55, 1.65, 3.2, 0.9],
                color_end: [1.4, 2.1, 2.8, 0.0],
                size_start: 0.05,
                size_end: 0.09,
                velocity_stretch: 1.4,
                soft_depth_fade: 0.2,
                depth_collision: true,
                bounce: 0.35,
                fixed_dt: 0.0,
            },
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_particles >= MIN_PARTICLE_CAPACITY
                && self.max_particles <= MAX_PARTICLE_CAPACITY,
            "particle emitter max_particles {} outside [{MIN_PARTICLE_CAPACITY}, {MAX_PARTICLE_CAPACITY}]",
            self.max_particles
        );
        ensure!(
            self.emit_rate.is_finite() && self.emit_rate >= 0.0,
            "particle emit_rate must be non-negative and finite"
        );
        ensure!(
            self.lifetime[0].is_finite()
                && self.lifetime[1].is_finite()
                && self.lifetime[0] > 0.0
                && self.lifetime[1] >= self.lifetime[0],
            "particle lifetime range must satisfy 0 < min <= max"
        );
        ensure!(
            self.speed[0].is_finite()
                && self.speed[1].is_finite()
                && self.speed[0] >= 0.0
                && self.speed[1] >= self.speed[0],
            "particle speed range must satisfy 0 <= min <= max"
        );
        ensure!(
            self.size_start.is_finite()
                && self.size_end.is_finite()
                && self.size_start > 0.0
                && self.size_end >= 0.0,
            "particle sizes must be finite and positive"
        );
        Ok(())
    }
}

/// Extracted immutable emitter instance stored inside [`crate::render::RenderScene`].
#[derive(Clone, Debug)]
pub struct ExtractedEmitter {
    pub id: Id,
    pub world_origin: Vec3,
    pub world_direction: Vec3,
    pub config: ParticleEmitter,
}

#[derive(Clone, Debug, Default)]
pub struct ExtractedParticles {
    pub emitters: Vec<ExtractedEmitter>,
}

/// Built-in snapshot extractor for [`PARTICLE_EMITTER`] components across all entities.
pub const SNAPSHOT: SnapshotComponent = SnapshotComponent {
    key: PARTICLE_EMITTER,
    prepare_deformation: None,
    copy_setting: false,
    related_settings: &[],
    extract: Some(extract_emitters),
};

fn extract_emitters(ctx: &mut SnapshotContext<'_>) -> Result<Option<SnapshotValue>> {
    let entries = ctx.all_typed::<ParticleEmitter>(PARTICLE_EMITTER)?;
    let mut emitters = Vec::with_capacity(entries.len());
    for (id, config) in entries {
        config.validate()?;
        if !config.enabled {
            continue;
        }
        let world = ctx.transform(id).unwrap_or(Mat4::IDENTITY);
        let world_origin = world.transform_point3(Vec3::ZERO);
        let local_dir = Vec3::from(config.direction);
        let world_direction = world
            .transform_vector3(if local_dir.length_squared() > 1e-8 {
                local_dir
            } else {
                Vec3::Y
            })
            .normalize_or_zero();
        emitters.push(ExtractedEmitter {
            id,
            world_origin,
            world_direction: if world_direction.length_squared() > 1e-8 {
                world_direction
            } else {
                Vec3::Y
            },
            config,
        });
    }
    if emitters.is_empty() {
        return Ok(None);
    }
    Ok(Some(Arc::new(ExtractedParticles { emitters })))
}
