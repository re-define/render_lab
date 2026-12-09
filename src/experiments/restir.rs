//! Synthetic ReSTIR hall benchmark scene, 65k light bank, and experiment light registration.
//!
//! The core ReSTIR DI lighting runtime lives in [`crate::render::lighting::restir`].
pub mod scene;

pub use crate::render::lighting::restir::{
    LIGHT_MAX, SETTING, Settings, camera, check_cluster_mode, color_revision, decode, read,
};
#[cfg(test)]
use crate::render::lighting::restir::{LightSource, RayBackend, Restir, Sampling, graph};
#[cfg(test)]
use crate::scene::World;
#[cfg(test)]
use anyhow::Result;

#[cfg(test)]
mod geometry_assets_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        render::{
            FrameGraph, MaterialPrograms, Snapshot, accel::Traversal, denoise::Denoise,
            lighting::diffuse_gi::DiffuseGi,
        },
        rhi::Backend,
    };
    use anyhow::ensure;
    use glam::Vec3;
    use std::sync::Arc;

    #[test]
    fn selects_only_enabled_ray_features() {
        use crate::rhi::RayCapabilities;
        let mut cfg = Settings::default();
        let mut caps = RayCapabilities::default();
        assert_eq!(cfg.resolve_rays(caps, false).unwrap(), Traversal::Software);
        cfg.rays = RayBackend::Hardware;
        assert!(cfg.resolve_rays(caps, false).is_err());
        caps.pipeline = true;
        assert!(cfg.resolve_rays(caps, true).is_err());
        caps.clusters = true;
        assert_eq!(cfg.resolve_rays(caps, true).unwrap(), Traversal::Pipeline);
        cfg.rays = RayBackend::Inline;
        assert!(cfg.resolve_rays(caps, false).is_err());
        cfg.rays = RayBackend::Auto;
        caps.inline = true;
        cfg.gi = DiffuseGi::Multi;
        assert_eq!(cfg.resolve_rays(caps, false).unwrap(), Traversal::Pipeline);
        cfg.gi = DiffuseGi::Direct;
        assert_eq!(cfg.resolve_rays(caps, false).unwrap(), Traversal::Inline);
        cfg.rays = RayBackend::Inline;
        caps.pipeline = false;
        assert_eq!(cfg.resolve_rays(caps, false).unwrap(), Traversal::Inline);
        assert!(cfg.resolve_rays(caps, true).is_err());
    }

    fn snapshot() -> Result<Snapshot> {
        let materials = MaterialPrograms::default();
        crate::render::SceneExtractor::from_registry(crate::experiments::snapshot_registry())
            .snapshot(
                &scene::scene()?,
                camera("overview")?,
                [127, 79],
                Arc::new(materials),
            )
    }

    fn temporal_technique() -> Result<Arc<dyn crate::render::Technique>> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        Ok(crate::render::lighting::LightStack::open_with(
            &scene::scene()?,
            &MaterialPrograms::default(),
            &pool,
            super::super::assembly::EXPERIMENT_LIGHTING,
        )?
        .unwrap()
        .0)
    }

    #[test]
    fn declares_the_history_and_shader_dependencies() -> Result<()> {
        let mut snapshot = snapshot()?;
        let technique = Restir::with_generation(scene::lights(), 1);
        let active = temporal_technique()?;
        crate::render::post::Sequence::default().assign(Default::default(), &active, &mut snapshot);
        assert_eq!(snapshot.temporal.as_ref().unwrap().jitter, [0.; 2]);
        // 1. Default NRD ReLAX direct + indirect denoising dependency graph.
        let relax_cfg = Settings {
            gi: DiffuseGi::Multi,
            ..Settings::default()
        };
        let plan = graph::build(&snapshot, &technique, relax_cfg)?.compile()?;
        let step = |prefix| {
            plan.steps()
                .iter()
                .find(|step| plan.graph().passes[step.index].name.starts_with(prefix))
                .unwrap_or_else(|| panic!("missing pass prefix '{prefix}'"))
        };
        let initial = step("ReSTIR: initial candidate");
        let initial_vis = step("ReSTIR: trace initial visibility");
        let temporal = step("ReSTIR: temporal resampling");
        let spatial = step("ReSTIR: spatial");
        let shadow = step("Trace one");
        let commit = step("Store results");
        let relax_pre = step("ReLAX Direct: pre-pass");
        let relax_temp = step("ReLAX Direct: temporal accumulation");
        let relax_fix = step("ReLAX Direct: history fix");
        let relax_a8 = step("ReLAX Direct: À-trous step 8");
        let relax_clamp = step("ReLAX Direct: history clamping");
        let gi_resolve = step("GI-1.2 interpolate");
        let relax_ind_pre = step("ReLAX Indirect: pre-pass");
        let relax_ind_clamp = step("ReLAX Indirect: history clamping");
        let lookup = step("Validate ReSTIR surface");
        let motion = step("Resolve visibility motion");
        assert!(lookup.parents.contains(&motion.index));
        assert!(initial_vis.parents.contains(&initial.index));
        assert!(temporal.parents.contains(&initial_vis.index));
        assert!(temporal.parents.contains(&lookup.index));
        assert!(spatial.parents.contains(&temporal.index));
        assert!(shadow.parents.contains(&spatial.index));
        assert!(commit.parents.contains(&shadow.index));
        assert!(commit.parents.contains(&temporal.index));
        assert!(relax_pre.parents.contains(&shadow.index));
        assert!(relax_temp.parents.contains(&relax_pre.index));
        assert!(relax_temp.parents.contains(&motion.index));
        assert!(relax_fix.parents.contains(&relax_temp.index));
        assert!(relax_clamp.parents.contains(&relax_a8.index));
        assert!(relax_ind_pre.parents.contains(&gi_resolve.index));
        assert!(step("Shade PBR").parents.contains(&relax_clamp.index));
        assert!(step("Shade PBR").parents.contains(&relax_ind_clamp.index));
        assert!(
            !plan
                .graph()
                .passes
                .iter()
                .any(|p| p.name == "Temporal AA resolve")
        );

        // 2. Legacy SVGF 2.0 dependency graph remains intact when selected.
        let svgf_cfg = Settings {
            denoise: Denoise::Svgf,
            ..Settings::default()
        };
        let svgf_plan = graph::build(&snapshot, &technique, svgf_cfg)?.compile()?;
        let svgf_step = |prefix| {
            svgf_plan
                .steps()
                .iter()
                .find(|step| {
                    svgf_plan.graph().passes[step.index]
                        .name
                        .starts_with(prefix)
                })
                .unwrap_or_else(|| panic!("missing SVGF pass prefix '{prefix}'"))
        };
        let moments = svgf_step("SVGF:");
        let svgf_commit = svgf_step("Store results");
        let last_filter = svgf_step("À-trous denoise step 16");
        assert!(moments.parents.contains(&svgf_step("Trace one").index));
        assert!(svgf_commit.parents.contains(&moments.index));
        assert!(svgf_step("Shade PBR").parents.contains(&last_filter.index));

        // 3. Authored directional sun + bounded finite local lights activate both the GPU 3D Local
        //    Light Grid (clear -> build -> initial) and NRD SIGMA sun shadow denoiser (shadow ->
        //    sigma_spatial -> sigma_temporal -> relax_direct_clamp).
        let mut authored_world = scene::scene()?;
        authored_world.spawn(crate::scene::Entity {
            local: crate::scene::Light::aiming(Vec3::new(0.3, -1.0, -0.25))?,
            light: Some(Box::new(crate::scene::Light::directional(
                [1.0, 0.9, 0.8],
                2.0,
            ))),
            ..Default::default()
        });
        authored_world.spawn(crate::scene::Entity {
            local: glam::Mat4::from_translation(Vec3::new(0.0, 3.0, -2.0)),
            light: Some(Box::new(crate::scene::Light::point(
                [1.0, 0.7, 0.3],
                24.0,
                16.0,
            ))),
            ..Default::default()
        });
        let authored_snap = Snapshot::new(
            &authored_world,
            camera("overview")?,
            [64, 48],
            Default::default(),
        )?;
        let authored_plan = graph::build(
            &authored_snap,
            &technique,
            Settings {
                light_source: LightSource::Scene,
                ..Settings::default()
            },
        )?
        .compile()?;
        let authored_step = |prefix| {
            authored_plan
                .steps()
                .iter()
                .find(|step| {
                    authored_plan.graph().passes[step.index]
                        .name
                        .starts_with(prefix)
                })
                .unwrap_or_else(|| panic!("missing authored pass prefix '{prefix}'"))
        };
        let grid_clear = authored_step("ReSTIR: clear 3D local light grid");
        let grid_build = authored_step("ReSTIR: build 3D local light grid");
        let auth_initial = authored_step("ReSTIR: initial candidate");
        let auth_shadow = authored_step("Trace one");
        let sigma_spatial = authored_step("NRD SIGMA: contact-hardening sun spatial");
        let sigma_temporal = authored_step("NRD SIGMA: temporal sun stabilization");
        let auth_clamp = authored_step("ReLAX Direct: history clamping");
        assert!(grid_build.parents.contains(&grid_clear.index));
        assert!(auth_initial.parents.contains(&grid_build.index));
        assert!(sigma_spatial.parents.contains(&auth_shadow.index));
        assert!(sigma_temporal.parents.contains(&sigma_spatial.index));
        assert!(auth_clamp.parents.contains(&sigma_temporal.index));
        Ok(())
    }

    #[test]
    fn motion_is_shared_on_demand_and_jitter_follows_the_post_backend() -> Result<()> {
        use crate::render::{
            SceneExtractor,
            post::{self, Mode},
        };
        let mut world = scene::scene()?;
        let (entity, mut cfg) = read(&world)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let programs = MaterialPrograms::default();
        let active = crate::render::lighting::LightStack::open_with(
            &world,
            &programs,
            &pool,
            super::super::assembly::EXPERIMENT_LIGHTING,
        )?
        .unwrap()
        .0;
        let programs = Arc::new(programs);
        let mut extractor = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let mut sequence = post::Sequence::default();
        let mut post = post::Settings::default();
        let mut camera = camera("overview")?;
        for (sampling, denoise, taa, cut) in [
            (Sampling::Ris, Denoise::Spatial, false, false),
            (Sampling::Restir, Denoise::Off, false, false),
            (Sampling::Ris, Denoise::Svgf, false, false),
            (Sampling::Ris, Denoise::Relax, false, false),
            (Sampling::Restir, Denoise::Svgf, true, false),
            (Sampling::Restir, Denoise::Relax, true, false),
            (Sampling::Restir, Denoise::Relax, true, true),
        ] {
            cfg.sampling = sampling;
            cfg.denoise = denoise;
            world
                .entities
                .get_mut(&entity)
                .unwrap()
                .components
                .insert(SETTING.into(), serde_json::to_value(cfg)?);
            post.select(if taa { Mode::Taa } else { Mode::Off });
            if cut {
                camera.target.x += 100.;
            }
            let mut view = extractor.snapshot(&world, camera, [64, 48], programs.clone())?;
            sequence.assign(post, &active, &mut view);
            assert_eq!(view.temporal.is_some(), cfg.uses_history() || taa);
            if let Some(frame) = &view.temporal {
                assert_eq!(frame.jitter != [0.; 2], taa);
                if cut {
                    assert!(frame.previous_scene.is_none());
                }
            }
            let graph = active.build(&view)?;
            let passes = |name| graph.passes.iter().filter(|p| p.name == name).count();
            assert_eq!(
                passes("Resolve visibility motion"),
                usize::from(cfg.uses_history() || taa)
            );
            assert_eq!(
                passes("Validate ReSTIR surface correspondence"),
                usize::from(cfg.uses_history())
            );
            assert_eq!(passes("Temporal AA resolve"), usize::from(taa));
            graph.compile()?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn scene_lights_drive_restir_and_can_be_disabled() -> Result<()> {
        use crate::{
            render::SceneExtractor,
            scene::{Entity, Light},
        };
        let mut world = scene::scene()?;
        let light = world.spawn(Entity {
            local: Light::aiming(Vec3::new(0.3, -1., -0.25))?,
            light: Some(Box::new(Light::directional([1., 0.6, 0.2], 2.))),
            ..Default::default()
        });
        let materials = Arc::new(MaterialPrograms::default());
        let technique = Restir::with_light_bank(scene::lights());
        let mut extractor = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let mut gpu = Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut draw = |world: &World, light_source| {
            let view =
                extractor.snapshot(world, camera("overview")?, [127, 79], materials.clone())?;
            let cfg = Settings {
                light_source,
                sampling: Sampling::Reference,
                denoise: Denoise::Off,
                lights: 32,
                ..Default::default()
            };
            gpu.execute(graph::build(&view, &technique, cfg)?.compile()?, &pool)
        };
        let lit = draw(&world, LightSource::Auto)?;
        assert_eq!(lit.pixels, draw(&world, LightSource::Scene)?.pixels);
        world
            .entities
            .get_mut(&light)
            .unwrap()
            .light
            .as_mut()
            .unwrap()
            .enabled = false;
        let dark = draw(&world, LightSource::Auto)?;
        assert_eq!(dark.pixels, draw(&world, LightSource::Scene)?.pixels);
        assert!(
            lit.pixels
                .chunks_exact(4)
                .zip(dark.pixels.chunks_exact(4))
                .filter(|(bright, dim)| bright[2] > dim[2].saturating_add(8))
                .count()
                > 100
        );
        assert_ne!(dark.pixels, draw(&world, LightSource::Bank)?.pixels);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn animated_shadow_casters_reuse_rigid_bvh_and_cast_shadows() -> Result<()> {
        use crate::{
            rdg::Storage,
            render::SceneExtractor,
            scene::{Entity, Instance, Skin},
        };
        use glam::Mat4;
        let mut world = scene::scene()?;
        let mut mesh = crate::assets::primitives::cube();
        mesh.joints = vec![[0; 4]; mesh.positions.len()];
        mesh.weights = vec![[1., 0., 0., 0.]; mesh.positions.len()];
        let mesh = world.spawn(Entity {
            mesh: Some(Arc::new(mesh)),
            ..Default::default()
        });
        let joint = world.spawn(Entity {
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(2.4, 0.35, 2.4),
                glam::Quat::IDENTITY,
                Vec3::new(-0.15, 2., -2.),
            ),
            ..Default::default()
        });
        let skin = world.spawn(Entity {
            skin: Some(Box::new(Skin {
                joints: vec![joint],
                inverse_bind: vec![Mat4::IDENTITY],
            })),
            ..Default::default()
        });
        world.spawn(Entity {
            instance: Some(Instance::new(mesh, None)),
            skin_binding: Some(skin),
            ..Default::default()
        });
        world.validate()?;
        let materials = Arc::new(MaterialPrograms::default());
        let technique = Restir::with_light_bank(scene::lights());
        let mut extractor = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let camera = camera("overview")?;
        let cfg = Settings {
            lights: 32,
            sampling: Sampling::Reference,
            denoise: Denoise::Off,
            ..Default::default()
        };
        let mut build = |world: &World| {
            graph::build(
                &extractor.snapshot(world, camera, [193, 121], materials.clone())?,
                &technique,
                cfg,
            )
        };
        let before = build(&world)?;
        world.entities.get_mut(&joint).unwrap().local.w_axis.x += 0.65;
        let after = build(&world)?;
        fn source(graph: &FrameGraph, name: &str) -> Arc<[u8]> {
            let (
                _,
                Storage::Buffer {
                    initial: Some(data),
                    ..
                },
            ) = graph.resources.iter().find(|(n, _)| n == name).unwrap()
            else {
                panic!("expected initialized buffer");
            };
            data.clone()
        }
        for name in [
            "Many-light shadow BVH",
            "Shadow caster triangles",
            "Resident mesh vertices",
        ] {
            assert!(
                Arc::ptr_eq(&source(&before, name), &source(&after, name)),
                "{name}"
            );
        }
        assert!(
            after
                .passes
                .iter()
                .any(|p| p.name == "Gather shared ray triangles")
        );
        // Disable only traversal of the deformed BVH and compare lit pixels below.
        let mut without_skinned_shadows = build(&world)?;
        let (
            _,
            Storage::Buffer {
                initial: Some(controls),
                ..
            },
        ) = without_skinned_shadows
            .resources
            .iter_mut()
            .find(|(name, _)| name == "ReSTIR controls")
            .unwrap()
        else {
            unreachable!()
        };
        Arc::make_mut(controls)[40..44].fill(0);

        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut gpu = Backend::open()?;
        let before = gpu.execute(before.compile()?, &pool)?;
        let after = gpu.execute(after.compile()?, &pool)?;
        assert!(after.profile.resident_upload_bytes < before.profile.resident_upload_bytes);
        let no_shadow = gpu.execute(without_skinned_shadows.compile()?, &pool)?;
        assert!(
            after
                .pixels
                .chunks_exact(4)
                .zip(no_shadow.pixels.chunks_exact(4))
                .filter(|(with, without)| with != without)
                .count()
                > 20
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn temporal_reuse_and_filter_approach_the_all_lights_reference() -> Result<()> {
        let mut snapshot = snapshot()?;
        let bank = scene::lights();
        let technique = Restir::with_generation(bank.clone(), 1);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut gpu = Backend::open()?;
        let active = temporal_technique()?;
        let mut sequence = crate::render::post::Sequence::default();
        let mut draw = |technique: &Restir, cfg| {
            sequence.assign(Default::default(), &active, &mut snapshot);
            gpu.execute(graph::build(&snapshot, technique, cfg)?.compile()?, &pool)
        };
        let mut cfg = Settings {
            lights: 128,
            sampling: Sampling::Reference,
            denoise: Denoise::Off,
            ..Default::default()
        };
        let reference = draw(&technique, cfg)?;
        cfg.sampling = Sampling::Uniform;
        let uniform = draw(&technique, cfg)?;
        let error = |pixels: &[u8]| {
            pixels
                .iter()
                .zip(&reference.pixels)
                .map(|(&a, &b)| {
                    let d = i64::from(a) - i64::from(b);
                    d * d
                })
                .sum::<i64>()
        };
        for mode in [Denoise::Svgf, Denoise::Relax] {
            let technique = Restir::with_generation(bank.clone(), 10 + mode as u64);
            let restarted = Restir::with_generation(bank.clone(), 20 + mode as u64);
            cfg.sampling = Sampling::Restir;
            cfg.denoise = mode;
            let cold = draw(&technique, cfg)?;
            let mut warm = None;
            for _ in 0..10 {
                warm = Some(draw(&technique, cfg)?);
            }
            let warm = warm.unwrap();
            assert!(
                error(&warm.pixels) < error(&uniform.pixels) / 3,
                "mode={mode:?} warm error {} not < uniform/3 {}",
                error(&warm.pixels),
                error(&uniform.pixels) / 3
            );
            assert_ne!(cold.pixels, warm.pixels);
            // Verify steady-state temporal stability (no 21x black-popping or 1-spp history-chopping flicker).
            let next = draw(&technique, cfg)?;
            let mean_abs_delta: f64 = warm
                .pixels
                .chunks_exact(4)
                .zip(next.pixels.chunks_exact(4))
                .map(|(a, b)| {
                    let da = (f64::from(a[2]) - f64::from(b[2])).abs();
                    let dg = (f64::from(a[1]) - f64::from(b[1])).abs();
                    let db = (f64::from(a[0]) - f64::from(b[0])).abs();
                    (da + dg + db) / 3.0
                })
                .sum::<f64>()
                / (warm.pixels.len() / 4) as f64;
            assert!(
                mean_abs_delta < 4.5,
                "excessive ReSTIR+{mode:?} steady-state frame flicker: mean_abs_delta={mean_abs_delta:.3}/255"
            );
            let reset = draw(&restarted, cfg)?;
            assert_eq!(
                cold.pixels, reset.pixels,
                "scene setup must reset the GPU history for {mode:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn mixed_scene_switches_estimators_and_filters_on_the_same_direct_input() -> Result<()> {
        use crate::render::{SceneExtractor, ibl, lighting::LightStack, post};
        use crate::scene::{Entity, Shading};
        let mut world = scene::scene()?;
        for entity in world.entities.values_mut() {
            if let Some(material) = &mut entity.material
                && matches!(entity.name.as_str(), "Blue ceramic" | "Iron oxide")
            {
                material.shading = Shading::Toon;
            }
        }
        world.spawn(Entity {
            name: "Environment light settings".into(),
            components: [(
                ibl::SETTING.into(),
                serde_json::json!({
                    "exposure": -4., "yaw": 0., "sky": false, "view": "combined",
                }),
            )]
            .into(),
            ..Default::default()
        });
        world.validate()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let mut gpu = Backend::open()?;
        let materials = MaterialPrograms::default();
        let (technique, camera) = LightStack::open_with(
            &world,
            &materials,
            &pool,
            super::super::assembly::EXPERIMENT_LIGHTING,
        )?
        .unwrap();
        let materials = Arc::new(materials);
        let mut extract = SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let mut sequence = post::Sequence::default();
        let (id, value) = world.first_raw_component(SETTING).unwrap();
        let mut config = value.clone();
        config["sampling"] = "reference".into();
        config["lights"] = 32.into();
        config["reference_samples"] = 32.into();
        config["rays"] = "software".into();
        let mut images = Vec::new();
        for (gi, denoise) in [
            ("direct", "off"),
            ("single", "off"),
            ("uncached", "off"),
            ("uncached", "spatial"),
            ("direct", "off"),
        ] {
            config["gi"] = gi.into();
            config["denoise"] = denoise.into();
            world.set_setting(id, SETTING, config.clone());
            for step in 0..6 {
                let mut view = extract.snapshot(&world, camera, [320, 180], materials.clone())?;
                sequence.assign(Default::default(), &technique, &mut view);
                let graph = technique.build(&view)?;
                let has = |name| graph.passes.iter().any(|p| p.name == name);
                assert!(has("Stratified direct-light reference"));
                assert_eq!(
                    has("Uncached GI: average first-hit radiance"),
                    gi == "uncached"
                );
                assert_eq!(has("À-trous denoise step 1"), denoise == "spatial");
                assert_eq!(
                    graph
                        .resources
                        .iter()
                        .any(|(name, _)| name == "GI-1.2 world radiance cells"),
                    gi == "single"
                );
                assert!(
                    graph
                        .resources
                        .iter()
                        .any(|(name, _)| name.contains("environment") || name.contains("IBL")),
                    "missing environment provider"
                );
                let frame = gpu.execute(graph.compile()?, &pool)?;
                if step == 5 {
                    images.push(frame.pixels);
                }
            }
        }
        let changed = |a: usize, b: usize| {
            images[a]
                .chunks_exact(4)
                .zip(images[b].chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count()
        };
        assert_eq!(
            changed(0, 4),
            0,
            "restoring direct-only must restore the fixed reference image"
        );
        for (a, b) in [(0, 1), (0, 2), (1, 2), (2, 3)] {
            assert!(changed(a, b) > 32, "switch {a}->{b} changed too few pixels");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn core_engine_runs_restir_world_without_experiment_loader() -> Result<()> {
        let mut world = World::demo();
        world.spawn(crate::scene::Entity {
            local: crate::scene::Light::aiming(Vec3::new(0.4, -1.0, -0.3))?,
            light: Some(Box::new(crate::scene::Light::directional(
                [1.0, 0.9, 0.8],
                3.0,
            ))),
            ..Default::default()
        });
        world.spawn(crate::scene::Entity {
            name: "Core ReSTIR settings".into(),
            components: [(
                SETTING.into(),
                serde_json::to_value(Settings {
                    sampling: Sampling::Reference,
                    denoise: Denoise::Off,
                    reference_samples: 32,
                    ..Default::default()
                })?,
            )]
            .into(),
            ..Default::default()
        });
        world.validate()?;
        let mut engine =
            crate::engine::Engine::new(world, Arc::new(crate::render::Forward::default()))?;
        engine.reconfigure_world((*engine.world).clone())?;
        let mut console = crate::console::Console::default();
        let reply = console.execute(&mut engine, &[], "restir rays status")?;
        assert!(reply.contains("active"), "unexpected reply: {reply}");
        engine.set_ordered_completions(true);
        assert!(engine.tick(1. / 60., [128, 96])?);
        let start = std::time::Instant::now();
        let frame = loop {
            if let Some(res) = engine.take_frame() {
                break res.map_err(anyhow::Error::msg)?;
            }
            ensure!(
                start.elapsed() < std::time::Duration::from_secs(15),
                "core ReSTIR frame timeout"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert_eq!(frame.pixels.len(), 128 * 96 * 4);
        ensure!(
            frame
                .passes
                .iter()
                .any(|p| p.name.contains("direct-light") || p.name.contains("shadow")),
            "expected core ReSTIR direct-lighting pass in core Engine"
        );
        Ok(())
    }
}
