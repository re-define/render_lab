//! Integration tests verifying `config::simulation` overrides propagate into physics,
//! movement, and animation defaults without polluting L0 `src/config` with upward imports.
use anyhow::Result;
use glam::Vec3;
use render_lab::{
    animation::{InertialOffset, InertialState, SimLodConfig},
    config::simulation::{SimulationConfig, with_simulation_config},
    movement::{
        character::{CharacterBody, MoverSettings},
        linear::LinearBody,
    },
    physics::Spring,
};

#[test]
fn scoped_simulation_config_overrides_in_process_without_child_process() -> Result<()> {
    let baseline = SimulationConfig::current();
    let mut custom = baseline;
    custom.physics.gravity_m_s2 = 3.71;
    custom.movement.max_step_m = 0.42;
    custom.animation.full_distance_m = 15.0;
    custom.animation.medium_distance_m = 30.0;
    with_simulation_config(custom, || {
        assert_eq!(SimulationConfig::current().physics.gravity_m_s2, 3.71);
        assert_eq!(MoverSettings::default().max_step, 0.42);
        assert_eq!(LinearBody::default().acceleration, Vec3::NEG_Y * 3.71);
        assert_eq!(SimLodConfig::default().full_distance, 15.0);
    })?;
    assert_eq!(
        SimulationConfig::current().physics.gravity_m_s2,
        baseline.physics.gravity_m_s2
    );
    Ok(())
}

#[test]
fn module_overrides_reach_new_simulation_components_and_preserve_authored_values() -> Result<()> {
    const CHILD: &str = "RENDER_LAB_SIM_CONFIG_TEST_CHILD";
    if let Ok(case) = std::env::var(CHILD) {
        if case == "invalid" {
            let error = render_lab::movement::validate_configuration()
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
        render_lab::movement::validate_configuration()?;
        let cfg = SimulationConfig::current();
        let body = CharacterBody::new(Vec3::ZERO);
        assert_eq!(
            (body.particle.mass, body.gravity, body.settings.max_step),
            (72., 7., 0.23)
        );
        assert_eq!(
            (body.capsule.radius, cfg.physics.limb_solver_iterations),
            (0.25, 3)
        );
        assert_eq!(LinearBody::default().acceleration, Vec3::NEG_Y * 7.);
        assert_eq!(SimLodConfig::default().full_distance, 8.);
        let authored: MoverSettings = serde_json::from_str(r#"{"max_step":0.5}"#)?;
        assert_eq!(authored.max_step, 0.5);
        assert_eq!(authored.walkable_normal_y, 0.8);
        let authored_slope: MoverSettings = serde_json::from_str(r#"{"walkable_normal_y":0.72}"#)?;
        assert_eq!(authored_slope.walkable_normal_y, 0.72);
        assert_eq!(
            (
                cfg.movement.linear_wall_friction,
                cfg.movement.linear_support_friction
            ),
            (0.3, 0.6)
        );
        let offset = InertialOffset {
            value: Vec3::X,
            velocity: Vec3::ZERO,
        };
        assert_eq!(offset.at(0.1), offset.at_with_rate(0.1, 8.));
        let mut transition = InertialState {
            elapsed: 0.,
            hip: offset,
            joints: vec![offset],
        };
        assert!(transition.advance(0.125, 1));
        assert!(!transition.advance(0.125, 1));
        let saved: Spring = serde_json::from_str(r#"{"rest_y":0.2,"velocity":0,"damping":530}"#)?;
        assert_eq!(Spring::new(0.).stiffness, 1300.);
        assert_eq!(
            (saved.mass, saved.stiffness, saved.damping),
            (12., 1300., 530.)
        );
        let body = CharacterBody::new(Vec3::ZERO);
        assert_eq!(
            (body.particle.mass, body.gravity, body.jump_impulse),
            (72., 7., 180.)
        );
        let linear = LinearBody::default();
        assert_eq!(linear.acceleration, Vec3::NEG_Y * 7.);
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let write = |name: &str, original: &str, fields: &[(&str, serde_json::Value)]| -> Result<()> {
        let mut value: serde_json::Value = serde_json::from_str(original)?;
        for (k, v) in fields {
            *value.pointer_mut(k).expect("existing tuning field") = v.clone();
        }
        std::fs::write(dir.path().join(name), serde_json::to_vec(&value)?)?;
        Ok(())
    };
    write(
        "movement.json",
        include_str!("../config/movement.json"),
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
        include_str!("../config/animation.json"),
        &[
            ("/full_distance_m", 8.into()),
            ("/inertial_decay_per_s", 8.into()),
            ("/inertial_horizon_s", 0.25.into()),
        ],
    )?;
    for (case, iterations) in [("valid", 3), ("invalid", 0)] {
        write(
            "physics.json",
            include_str!("../config/physics.json"),
            &[
                ("/gravity_m_s2", 7.into()),
                ("/capsule_radius_m", 0.25.into()),
                ("/spring/stiffness_n_m", 1300.into()),
                ("/spring/mass_kg", 12.into()),
                ("/limb_solver_iterations", iterations.into()),
            ],
        )?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "module_overrides_reach_new_simulation_components_and_preserve_authored_values",
            ])
            .env("RENDER_LAB_CONFIG_DIR", dir.path())
            .env(CHILD, case)
            .status()?;
        assert!(status.success(), "{case}");
    }
    Ok(())
}
