//! Resolve project-wide simulation defaults once. Pure L0 POD types with zero upward module
//! dependencies and thread-local test/runtime override scopes.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, path::Path, sync::LazyLock, time::Duration};

use super::Checked;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Physics {
    pub gravity_m_s2: f32,
    pub capsule_radius_m: f32,
    pub capsule_height_m: f32,
    pub limb_substep_hz: u16,
    pub limb_solver_iterations: u8,
    pub rotating_sweep_iterations: u16,
    pub triangle_sweep_iterations: u16,
    pub spring: SpringTuning,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringTuning {
    pub mass_kg: f32,
    pub stiffness_n_m: f32,
    pub damping_ns_m: f32,
    pub min_travel_m: f32,
    pub max_travel_m: f32,
}

impl SpringTuning {
    fn validate(self) -> Result<()> {
        ensure!(
            self.mass_kg.is_finite()
                && self.mass_kg > 0.
                && self.stiffness_n_m.is_finite()
                && self.stiffness_n_m >= 0.
                && self.damping_ns_m.is_finite()
                && self.damping_ns_m >= 0.
                && self.min_travel_m.is_finite()
                && self.max_travel_m.is_finite()
                && self.min_travel_m <= 0.
                && self.max_travel_m >= 0.
                && self.min_travel_m <= self.max_travel_m,
            "invalid spring tuning"
        );
        Ok(())
    }
}

impl Physics {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.capsule_radius_m.is_finite()
                && self.capsule_radius_m > 0.
                && self.capsule_height_m.is_finite()
                && self.capsule_height_m >= 2. * self.capsule_radius_m,
            "invalid upright capsule tuning"
        );
        ensure!(
            self.rotating_sweep_iterations > 0 && self.triangle_sweep_iterations > 0,
            "sweep iteration limits must be positive"
        );
        self.spring.validate()?;
        ensure!(
            self.gravity_m_s2.is_finite() && self.gravity_m_s2 > 0.,
            "gravity_m_s2 must be finite and positive"
        );
        ensure!(
            self.limb_substep_hz > 0 && self.limb_solver_iterations > 0,
            "limb_substep_hz and limb_solver_iterations must be positive"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Movement {
    pub fixed_step_hz: u16,
    pub max_fixed_steps: u32,
    pub character_mass_kg: f32,
    pub jump_impulse_ns: f32,
    pub max_step_m: f32,
    pub traction: f32,
    pub air_control: f32,
    pub landing_friction: f32,
    pub wall_friction: f32,
    pub walkable_normal_y: f32,
    pub linear_wall_friction: f32,
    pub linear_support_friction: f32,
    pub crowd_neighbor_radius_m: f32,
}

impl Movement {
    pub(crate) fn fixed_step(&self) -> Duration {
        Duration::from_secs_f64(1. / f64::from(self.fixed_step_hz))
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.fixed_step_hz > 0 && self.max_fixed_steps > 0,
            "movement fixed clock requires a positive frequency and step limit"
        );
        ensure!(
            (0.0..=1.0).contains(&self.max_step_m)
                && self.traction.is_finite()
                && self.traction >= 0.
                && (0.0..=1.0).contains(&self.air_control)
                && (0.0..=2.0).contains(&self.landing_friction)
                && (0.0..=2.0).contains(&self.wall_friction)
                && (0.0..=1.0).contains(&self.walkable_normal_y),
            "invalid character mover settings"
        );
        ensure!(
            [self.linear_wall_friction, self.linear_support_friction]
                .into_iter()
                .all(|mu| mu.is_finite() && mu >= 0.),
            "linear friction coefficients must be finite and nonnegative"
        );
        ensure!(
            self.crowd_neighbor_radius_m.is_finite() && self.crowd_neighbor_radius_m > 0.,
            "crowd_neighbor_radius_m must be finite and positive"
        );
        ensure!(
            self.character_mass_kg.is_finite() && self.character_mass_kg > 0.,
            "character_mass_kg must be finite and positive"
        );
        ensure!(
            self.jump_impulse_ns.is_finite() && self.jump_impulse_ns > 0.,
            "jump_impulse_ns must be finite and positive"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Animation {
    pub simulation_lod_enabled: bool,
    pub full_distance_m: f32,
    pub medium_distance_m: f32,
    pub inertial_decay_per_s: f32,
    pub inertial_horizon_s: f32,
}

impl Animation {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.inertial_decay_per_s.is_finite()
                && self.inertial_decay_per_s > 0.
                && self.inertial_horizon_s.is_finite()
                && self.inertial_horizon_s >= 0.,
            "inertial decay must be positive and duration must be finite and nonnegative"
        );
        ensure!(
            self.full_distance_m.is_finite()
                && self.medium_distance_m.is_finite()
                && self.full_distance_m >= 0.
                && self.medium_distance_m >= self.full_distance_m,
            "expected 0 <= full_distance_m <= medium_distance_m"
        );
        Ok(())
    }
}

/// Complete simulation configuration snapshot for explicit injection or scoped test overrides.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationConfig {
    pub physics: Physics,
    pub movement: Movement,
    pub animation: Animation,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self::embedded()
    }
}

impl SimulationConfig {
    /// Embedded built-in defaults without touching process environment, filesystem, or thread-locals.
    pub fn embedded() -> Self {
        Self {
            physics: serde_json::from_str(include_str!("../../config/physics.json"))
                .expect("invalid embedded physics.json"),
            movement: serde_json::from_str(include_str!("../../config/movement.json"))
                .expect("invalid embedded movement.json"),
            animation: serde_json::from_str(include_str!("../../config/animation.json"))
                .expect("invalid embedded animation.json"),
        }
    }

    /// Load and validate all simulation configs from an explicit directory (falling back to
    /// embedded defaults for absent files), aggregating every parse/validation error.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let mut errors = Vec::new();
        let physics = super::read_from_dir::<Physics>(
            dir,
            "physics.json",
            include_str!("../../config/physics.json"),
        )
        .and_then(|v| {
            v.validate().context("invalid config/physics.json")?;
            Ok(v)
        });
        let movement = super::read_from_dir::<Movement>(
            dir,
            "movement.json",
            include_str!("../../config/movement.json"),
        )
        .and_then(|v| {
            v.validate().context("invalid config/movement.json")?;
            Ok(v)
        });
        let animation = super::read_from_dir::<Animation>(
            dir,
            "animation.json",
            include_str!("../../config/animation.json"),
        )
        .and_then(|v| {
            v.validate().context("invalid config/animation.json")?;
            Ok(v)
        });
        if let Err(e) = &physics {
            errors.push(format!("{e:#}"));
        }
        if let Err(e) = &movement {
            errors.push(format!("{e:#}"));
        }
        if let Err(e) = &animation {
            errors.push(format!("{e:#}"));
        }
        ensure!(
            errors.is_empty(),
            "invalid simulation configuration:\n{}",
            errors.join("\n")
        );
        Ok(Self {
            physics: physics.unwrap(),
            movement: movement.unwrap(),
            animation: animation.unwrap(),
        })
    }

    pub fn current() -> Self {
        Self {
            physics: physics(),
            movement: movement(),
            animation: animation(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        let mut errors = Vec::new();
        if let Err(e) = self.physics.validate() {
            errors.push(format!("physics: {e:#}"));
        }
        if let Err(e) = self.movement.validate() {
            errors.push(format!("movement: {e:#}"));
        }
        if let Err(e) = self.animation.validate() {
            errors.push(format!("animation: {e:#}"));
        }
        ensure!(errors.is_empty(), "{}", errors.join("; "));
        Ok(())
    }
}

thread_local! {
    static OVERRIDE: RefCell<Option<SimulationConfig>> = const { RefCell::new(None) };
}

/// Temporarily override simulation defaults on the current thread (useful for in-process tests
/// without spawning child processes or mutating global `LazyLock` state).
pub fn with_simulation_config<R>(cfg: SimulationConfig, f: impl FnOnce() -> R) -> Result<R> {
    cfg.validate()?;
    struct Reset(Option<SimulationConfig>);
    impl Drop for Reset {
        fn drop(&mut self) {
            OVERRIDE.with(|cell| *cell.borrow_mut() = self.0.take());
        }
    }
    let prior = OVERRIDE.with(|cell| cell.borrow_mut().replace(cfg));
    let _guard = Reset(prior);
    Ok(f())
}

static PHYSICS: LazyLock<Checked<Physics>> = LazyLock::new(|| {
    Checked::load(
        "physics.json",
        include_str!("../../config/physics.json"),
        Physics::validate,
    )
});
static MOVEMENT: LazyLock<Checked<Movement>> = LazyLock::new(|| {
    Checked::load(
        "movement.json",
        include_str!("../../config/movement.json"),
        Movement::validate,
    )
});
static ANIMATION: LazyLock<Checked<Animation>> = LazyLock::new(|| {
    Checked::load(
        "animation.json",
        include_str!("../../config/animation.json"),
        Animation::validate,
    )
});

pub(crate) fn physics() -> Physics {
    OVERRIDE.with(|cell| cell.borrow().map_or(PHYSICS.values, |c| c.physics))
}
pub(crate) fn movement() -> Movement {
    OVERRIDE.with(|cell| cell.borrow().map_or(MOVEMENT.values, |c| c.movement))
}
pub(crate) fn animation() -> Animation {
    OVERRIDE.with(|cell| cell.borrow().map_or(ANIMATION.values, |c| c.animation))
}
pub(crate) fn validate() -> Result<()> {
    let errors: Vec<&str> = [
        PHYSICS.error.as_deref(),
        MOVEMENT.error.as_deref(),
        ANIMATION.error.as_deref(),
    ]
    .into_iter()
    .flatten()
    .collect();
    ensure!(errors.is_empty(), "{}", errors.join("\n"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_defaults_load_from_dir_and_aggregate_errors() -> Result<()> {
        let embedded = SimulationConfig::embedded();
        assert_eq!(embedded, SimulationConfig::default());
        embedded.validate()?;

        let dir = tempfile::tempdir()?;
        assert_eq!(SimulationConfig::load_from_dir(dir.path())?, embedded);

        // Write invalid overrides for both physics and animation and confirm both errors surface.
        let mut phys = embedded.physics;
        phys.limb_solver_iterations = 0;
        let mut anim = embedded.animation;
        anim.inertial_decay_per_s = 0.0;
        std::fs::write(dir.path().join("physics.json"), serde_json::to_vec(&phys)?)?;
        std::fs::write(
            dir.path().join("animation.json"),
            serde_json::to_vec(&anim)?,
        )?;
        let err = SimulationConfig::load_from_dir(dir.path())
            .unwrap_err()
            .to_string();
        assert!(err.contains("physics.json"), "{err}");
        assert!(err.contains("animation.json"), "{err}");

        let mut invalid = embedded;
        invalid.physics.gravity_m_s2 = -1.0;
        invalid.movement.fixed_step_hz = 0;
        let agg = invalid.validate().unwrap_err().to_string();
        assert!(
            agg.contains("physics:") && agg.contains("movement:"),
            "{agg}"
        );
        Ok(())
    }
}
