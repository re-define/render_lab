//! Resolve project-wide simulation defaults once. Pure L0 POD types with zero upward module
//! dependencies and thread-local test/runtime override scopes.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{cell::RefCell, sync::LazyLock, time::Duration};

use super::Checked;

#[derive(Clone, Copy, Debug, Deserialize)]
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

#[derive(Clone, Copy, Debug, Deserialize)]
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

#[derive(Clone, Copy, Debug, Deserialize)]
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

#[derive(Clone, Copy, Debug, Deserialize)]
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
#[derive(Clone, Copy, Debug)]
pub struct SimulationConfig {
    pub physics: Physics,
    pub movement: Movement,
    pub animation: Animation,
}

impl SimulationConfig {
    pub fn current() -> Self {
        Self {
            physics: physics(),
            movement: movement(),
            animation: animation(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.physics.validate()?;
        self.movement.validate()?;
        self.animation.validate()?;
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
    if let Some(error) = PHYSICS
        .error
        .as_ref()
        .or(MOVEMENT.error.as_ref())
        .or(ANIMATION.error.as_ref())
    {
        anyhow::bail!("{error}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        animation::SimLodConfig,
        movement::{
            character::{CharacterBody, MoverSettings},
            linear::LinearBody,
        },
    };
    use glam::Vec3;

    #[test]
    fn scoped_simulation_config_overrides_in_process_without_child_process() -> Result<()> {
        let baseline = SimulationConfig::current();
        let mut custom = baseline;
        custom.physics.gravity_m_s2 = 3.71;
        custom.movement.max_step_m = 0.42;
        custom.animation.full_distance_m = 15.0;
        custom.animation.medium_distance_m = 30.0;
        with_simulation_config(custom, || {
            assert_eq!(physics().gravity_m_s2, 3.71);
            assert_eq!(MoverSettings::default().max_step, 0.42);
            assert_eq!(LinearBody::default().acceleration, Vec3::NEG_Y * 3.71);
            assert_eq!(SimLodConfig::default().full_distance, 15.0);
        })?;
        assert_eq!(physics().gravity_m_s2, baseline.physics.gravity_m_s2);
        Ok(())
    }

    #[test]
    fn module_overrides_reach_new_simulation_components_and_preserve_authored_values() -> Result<()>
    {
        const CHILD: &str = "RENDER_LAB_SIM_CONFIG_TEST_CHILD";
        if let Ok(case) = std::env::var(CHILD) {
            if case == "invalid" {
                let error = crate::movement::validate_configuration()
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("physics.json") && error.contains("limb_solver_iterations"),
                    "{error}"
                );
                // An asset tool can still construct an infallible default on an invalid project.
                assert!(CharacterBody::new(Vec3::ZERO).validate().is_ok());
                return Ok(());
            }
            crate::movement::validate_configuration()?;
            let body = CharacterBody::new(Vec3::ZERO);
            assert_eq!(
                (body.particle.mass, body.gravity, body.settings.max_step),
                (72., 7., 0.23)
            );
            assert_eq!(
                (body.capsule.radius, physics().limb_solver_iterations),
                (0.25, 3)
            );
            assert_eq!(LinearBody::default().acceleration, Vec3::NEG_Y * 7.);
            assert_eq!(SimLodConfig::default().full_distance, 8.);
            let authored: MoverSettings = serde_json::from_str(r#"{"max_step":0.5}"#)?;
            assert_eq!(authored.max_step, 0.5);
            assert_eq!(authored.walkable_normal_y, 0.8);
            let authored_slope: MoverSettings =
                serde_json::from_str(r#"{"walkable_normal_y":0.72}"#)?;
            assert_eq!(authored_slope.walkable_normal_y, 0.72);
            assert_eq!(
                (
                    movement().linear_wall_friction,
                    movement().linear_support_friction
                ),
                (0.3, 0.6)
            );
            let offset = crate::animation::InertialOffset {
                value: Vec3::X,
                velocity: Vec3::ZERO,
            };
            assert_eq!(offset.at(0.1), offset.at_with_rate(0.1, 8.));
            let mut transition = crate::animation::InertialState {
                elapsed: 0.,
                hip: offset,
                joints: vec![offset],
            };
            assert!(transition.advance(0.125, 1));
            assert!(!transition.advance(0.125, 1));
            let saved: crate::physics::Spring =
                serde_json::from_str(r#"{"rest_y":0.2,"velocity":0,"damping":530}"#)?;
            assert_eq!(crate::physics::Spring::new(0.).stiffness, 1300.);
            assert_eq!(
                (saved.mass, saved.stiffness, saved.damping),
                (12., 1300., 530.)
            );
            let body = CharacterBody::new(Vec3::ZERO);
            assert_eq!(
                (body.particle.mass, body.gravity, body.jump_impulse),
                (72., 7., 180.)
            );
            let linear = crate::movement::linear::LinearBody::default();
            assert_eq!(linear.acceleration, Vec3::NEG_Y * 7.);
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let write =
            |name: &str, original: &str, fields: &[(&str, serde_json::Value)]| -> Result<()> {
                let mut value: serde_json::Value = serde_json::from_str(original)?;
                for (k, v) in fields {
                    *value.pointer_mut(k).expect("existing tuning field") = v.clone();
                }
                std::fs::write(dir.path().join(name), serde_json::to_vec(&value)?)?;
                Ok(())
            };
        write(
            "movement.json",
            include_str!("../../config/movement.json"),
            &[
                ("/character_mass_kg", 72.into()),
                ("/jump_impulse_ns", 180.into()),
                ("/max_step_m", 0.23.into()),
                ("/walkable_normal_y", 0.8.into()),
                ("/linear_wall_friction", 0.3.into()),
                ("/linear_support_friction", 0.6.into()),
            ],
        )?;
        write(
            "animation.json",
            include_str!("../../config/animation.json"),
            &[
                ("/full_distance_m", 8.into()),
                ("/inertial_decay_per_s", 8.into()),
                ("/inertial_horizon_s", 0.25.into()),
            ],
        )?;
        for (case, iterations) in [("valid", 3), ("invalid", 0)] {
            write(
                "physics.json",
                include_str!("../../config/physics.json"),
                &[
                    ("/gravity_m_s2", 7.into()),
                    ("/capsule_radius_m", 0.25.into()),
                    ("/spring/stiffness_n_m", 1300.into()),
                    ("/spring/mass_kg", 12.into()),
                    ("/limb_solver_iterations", iterations.into()),
                ],
            )?;
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "config::simulation::tests::module_overrides_reach_new_simulation_components_and_preserve_authored_values"])
                .env("RENDER_LAB_CONFIG_DIR", dir.path())
                .env(CHILD, case).status()?;
            assert!(status.success(), "{case}");
        }
        Ok(())
    }
}
