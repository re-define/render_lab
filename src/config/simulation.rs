//! Resolve project-wide simulation defaults once. Existing component saves retain their values.
use crate::{
    movement::character::MoverSettings,
    physics::{Capsule, Spring},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, de::DeserializeOwned};
use std::sync::LazyLock;

struct Checked<T> {
    values: T,
    error: Option<String>,
}

impl<T: DeserializeOwned> Checked<T> {
    fn load(name: &str, embedded: &str, validate: fn(&T) -> Result<()>) -> Self {
        let checked = super::module(name, embedded).and_then(|value| {
            validate(&value).with_context(|| format!("invalid config/{name}"))?;
            Ok(value)
        });
        match checked {
            Ok(values) => Self {
                values,
                error: None,
            },
            Err(error) => Self {
                // Infallible constructors can be called before engine startup (e.g. by asset tools).
                // The fallible assembly boundary still reports the original configuration error.
                values: serde_json::from_str(embedded)
                    .expect("invalid embedded simulation defaults"),
                error: Some(format!("{error:#}")),
            },
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Physics {
    pub gravity_m_s2: f32,
    capsule_radius_m: f32,
    capsule_height_m: f32,
    pub limb_substep_hz: u16,
    pub limb_solver_iterations: u8,
    pub rotating_sweep_iterations: u16,
    pub triangle_sweep_iterations: u16,
    pub spring: SpringTuning,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SpringTuning {
    pub mass_kg: f32,
    pub stiffness_n_m: f32,
    pub damping_ns_m: f32,
    pub min_travel_m: f32,
    pub max_travel_m: f32,
}

impl SpringTuning {
    pub fn plate(&self, rest_y: f32) -> Spring {
        Spring {
            rest_y,
            velocity: 0.,
            mass: self.mass_kg,
            stiffness: self.stiffness_n_m,
            damping: self.damping_ns_m,
            min_travel: self.min_travel_m,
            max_travel: self.max_travel_m,
        }
    }
}

impl Physics {
    pub fn capsule(&self) -> Capsule {
        Capsule {
            radius: self.capsule_radius_m,
            height: self.capsule_height_m,
            mask: u32::MAX,
        }
    }
    fn validate(&self) -> Result<()> {
        self.capsule().validate()?;
        ensure!(
            self.rotating_sweep_iterations > 0 && self.triangle_sweep_iterations > 0,
            "sweep iteration limits must be positive"
        );
        self.spring.plate(0.).validate()?;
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Movement {
    fixed_step_hz: u16,
    max_fixed_steps: u32,
    pub character_mass_kg: f32,
    pub jump_impulse_ns: f32,
    max_step_m: f32,
    traction: f32,
    air_control: f32,
    landing_friction: f32,
    wall_friction: f32,
    pub walkable_normal_y: f32,
    pub linear_wall_friction: f32,
    pub linear_support_friction: f32,
    pub crowd_neighbor_radius_m: f32,
}

impl Movement {
    pub(crate) fn clock(&self, name: &'static str) -> crate::engine::FixedDomain {
        crate::engine::FixedDomain {
            name,
            step: std::time::Duration::from_secs_f64(1. / f64::from(self.fixed_step_hz)),
            max_steps: self.max_fixed_steps,
        }
    }
    pub fn mover(&self) -> MoverSettings {
        MoverSettings {
            max_step: self.max_step_m,
            traction: self.traction,
            air_control: self.air_control,
            landing_friction: self.landing_friction,
            wall_friction: self.wall_friction,
            walkable_normal_y: self.walkable_normal_y,
        }
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.fixed_step_hz > 0 && self.max_fixed_steps > 0,
            "movement fixed clock requires a positive frequency and step limit"
        );
        self.mover().validate()?;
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Animation {
    pub simulation_lod_enabled: bool,
    pub full_distance_m: f32,
    pub medium_distance_m: f32,
    pub silver_drive_rate_per_s: f32,
    pub silver_brake_rate_per_s: f32,
    pub silver_turn_rate_per_s: f32,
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
        ensure!(
            [
                self.silver_drive_rate_per_s,
                self.silver_brake_rate_per_s,
                self.silver_turn_rate_per_s
            ]
            .into_iter()
            .all(|r| r.is_finite() && r > 0.),
            "Silver Wolf trajectory rates must be finite and positive"
        );
        Ok(())
    }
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

pub(crate) fn physics() -> &'static Physics {
    &PHYSICS.values
}
pub(crate) fn movement() -> &'static Movement {
    &MOVEMENT.values
}
pub(crate) fn animation() -> &'static Animation {
    &ANIMATION.values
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
        movement::{character::CharacterBody, linear::LinearBody},
    };
    use glam::Vec3;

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
            // Five NPCs exercises all three Citadel cohorts, including one authored bridge.
            let world = crate::experiments::citadel::scene_with_npcs(5)?;
            let bodies = world
                .entities
                .component_owners(crate::movement::character::CHARACTER_BODY);
            assert_eq!(bodies.len(), 5);
            for &id in bodies {
                let b = world
                    .typed_component::<CharacterBody>(
                        id,
                        crate::movement::character::CHARACTER_BODY,
                    )?
                    .unwrap();
                assert_eq!(
                    (b.particle.mass, b.gravity, b.jump_impulse),
                    (72., 7., 180.)
                );
            }
            let mut springs = Vec::new();
            for &id in world.entities.component_owners(crate::physics::SPRING) {
                springs.push(
                    world
                        .typed_component::<crate::physics::Spring>(id, crate::physics::SPRING)?
                        .unwrap()
                        .stiffness,
                );
            }
            assert!(springs.contains(&1300.)); // Inherited parkour fixture.
            assert!(springs.contains(&11500.)); // Authored footbridge.
            assert_eq!(springs.iter().filter(|s| **s == 9400.).count(), 8); // Authored chute pads.
            let (&id, _) = world
                .entities
                .iter()
                .find(|(_, e)| e.name == "Citadel dynamic rigid body 0-0")
                .unwrap();
            assert_eq!(
                world.linear_body(id)?.unwrap().acceleration,
                Vec3::NEG_Y * 7.
            );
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
