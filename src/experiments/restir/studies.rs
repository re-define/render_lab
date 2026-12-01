use super::{DiffuseGi, RayBackend, SETTING, Settings};
use crate::{
    experiments::vegetation,
    scene::{Entity, GiTexture, Shading, World},
};
use anyhow::Result;

fn enable(world: &mut World, rays: RayBackend) -> Result<()> {
    world.spawn(Entity {
        name: "Diffuse transport comparison".into(),
        components: [(
            SETTING.into(),
            serde_json::to_value(Settings {
                gi: DiffuseGi::Multi,
                rays,
                ..Default::default()
            })?,
        )]
        .into(),
        ..Default::default()
    });
    world.validate()
}
pub(in crate::experiments) fn enable_city(world: &mut World) -> Result<()> {
    world.spawn(Entity {
        name: "Urban diffuse probes".into(),
        components: [(
            SETTING.into(),
            serde_json::to_value(Settings {
                gi: DiffuseGi::Multi,
                rays: RayBackend::Hardware,
                light_source: super::LightSource::Scene,
                candidates: 2,
                ..Settings::default()
            })?,
        )]
        .into(),
        ..Default::default()
    });
    world.validate()
}

pub(in crate::experiments) fn enable_citadel(world: &mut World) -> Result<()> {
    world.spawn(Entity {
        name: "Citadel ReSTIR DI + GI-1.2 radiance cache".into(),
        components: [(
            SETTING.into(),
            serde_json::to_value(Settings {
                gi: DiffuseGi::Multi,
                rays: RayBackend::Auto,
                light_source: super::LightSource::Scene,
                candidates: 6,
                ..Settings::default()
            })?,
        )]
        .into(),
        ..Default::default()
    });
    world.validate()
}

pub fn forest_study() -> Result<World> {
    shade_forest(vegetation::scene()?, RayBackend::Auto)
}

fn shade_forest(mut world: World, rays: RayBackend) -> Result<World> {
    for e in world.entities.values_mut() {
        if let Some(m) = &mut e.material
            && let Shading::Custom(program) = &mut m.shading
        {
            match program.as_str() {
                "Vegetation pixels" => *program = "GI foliage".into(),
                "Tree bark" => *program = "GI bark".into(),
                "Meadow ground" => {
                    *program = "GI soil".into();
                    m.gi_hit.reflectance = Some([0.19, 0.23, 0.085]);
                    m.gi_hit.texture = GiTexture::Constant;
                }
                _ => {}
            }
        }
    }
    enable(&mut world, rays)?;
    Ok(world)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{console::Console, engine::Engine, render::SceneExtractor, rhi::Backend};

    #[test]
    fn hardware_ray_settings_default_to_multi_bounce_and_round_trip() -> Result<()> {
        let mut world = World::default();
        enable(&mut world, RayBackend::Hardware)?;
        let (_, defaults) = super::super::read(&world)?;
        assert_eq!(
            (defaults.gi, defaults.rays),
            (DiffuseGi::Multi, RayBackend::Hardware)
        );
        let raw = serde_json::to_value(defaults)?;
        assert_eq!(super::super::decode(&raw)?.rays, RayBackend::Hardware);
        Ok(())
    }

    #[test]
    #[ignore = "requires VK_KHR_ray_tracing_pipeline and VK_KHR_acceleration_structure"]
    fn hardware_proxies_match_software_visibility_and_update_in_wind() -> Result<()> {
        let mut engine = crate::experiments::open(forest_study()?)?;
        let mut console = Console::default();
        for cmd in [
            "vegetation shadows adaptive",
            "restir rays software",
            "restir gi direct",
            "restir reference",
            "restir denoise off",
            "post off",
        ] {
            console.execute(&mut engine, &[], cmd)?;
        }
        let mut gpu = Backend::open()?;
        let mut extractor = SceneExtractor::default();
        let mut capture = |engine: &Engine| {
            let mut view = extractor.snapshot(
                &engine.world,
                engine.camera,
                [256, 160],
                engine.materials.clone(),
            )?;
            view.buffer_atomic64 = gpu.buffer_atomic64();
            view.ray_caps = gpu.ray_capabilities();
            gpu.execute(engine.technique.build(&view)?.compile()?, &engine.tasks)
        };
        let has = |f: &crate::rhi::Frame, name: &str| f.passes.iter().any(|p| p.name == name);
        let software = capture(&engine)?;
        assert!(has(&software, "Refit ray BVH level"));
        console.execute(&mut engine, &[], "restir rays hardware")?;
        let hardware = capture(&engine)?;
        assert!(has(&hardware, "Trace hardware proxy shadow rays"));
        assert!(has(&hardware, "Build triangle BLAS") && has(&hardware, "Build scene TLAS"));
        assert!(
            !has(&hardware, "Refit ray BVH level")
                && !has(&hardware, "Gather shared ray triangles")
        );
        for counter in ["Detailed shadow triangles", "Coarse shadow triangles"] {
            assert!(software.counters[counter] > 0);
            assert_eq!(software.counters[counter], hardware.counters[counter]);
        }
        let different = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(p, q)| (0..3).any(|i| p[i].abs_diff(q[i]) > 3))
                .count()
        };
        let n = 256 * 160;
        assert_eq!(software.pixels.len(), n * 4);
        assert_eq!(hardware.pixels.len(), n * 4);
        let mismatch = different(&software.pixels, &hardware.pixels);
        assert!(
            mismatch < n / 100,
            "different RGB pixels at fixed wind phase: {mismatch}/{n}"
        );
        console.execute(&mut engine, &[], "restir rays inline")?;
        let inline = capture(&engine)?;
        assert!(has(&inline, "Trace inline proxy shadow rays"));
        assert!(different(&hardware.pixels, &inline.pixels) < n / 100);
        console.execute(&mut engine, &[], "restir gi multi")?;
        assert!(has(&capture(&engine)?, "GI-1.2 trace inline probe paths"));
        console.execute(&mut engine, &[], "restir gi direct")?;
        console.execute(&mut engine, &[], "restir rays hardware")?;
        console.execute(&mut engine, &[], "vegetation time 1.7")?;
        let gust = capture(&engine)?;
        assert!(gust.profile.acceleration_updates > 0);
        assert!(different(&hardware.pixels, &gust.pixels) > 0);
        console.execute(&mut engine, &[], "restir gi multi")?;
        let gi = capture(&engine)?;
        assert!(
            has(&gi, "GI-1.2 trace hardware probe paths")
                && has(&gi, "Trace hardware proxy shadow rays")
        );
        assert!(!has(&gi, "Refit ray BVH level") && !has(&gi, "Gather shared ray triangles"));
        assert_eq!(
            gi.passes
                .iter()
                .filter(|p| p.name == "Build scene TLAS")
                .count(),
            1
        );
        assert_eq!(
            console.execute(&mut engine, &[], "restir rays toggle")?,
            "restir rays software"
        );
        let fallback = capture(&engine)?;
        assert!(
            has(&fallback, "GI-1.2 trace diffuse probe paths")
                && has(&fallback, "Refit ray BVH level")
        );
        assert!(!has(&fallback, "Build scene TLAS"));
        assert_eq!(
            console.execute(&mut engine, &[], "restir rays toggle")?,
            "restir rays hardware"
        );
        assert!(has(&capture(&engine)?, "GI-1.2 trace hardware probe paths"));
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4"]
    fn forest_shadow_lod_partitions_all_casters_and_sun_extent_changes_visibility() -> Result<()> {
        let mut engine = crate::experiments::open(forest_study()?)?;
        let mut console = Console::default();
        let sun = *engine
            .world
            .entities
            .iter()
            .find(|(_, e)| e.name == "Late afternoon sun")
            .unwrap()
            .0;
        for command in [
            "restir gi direct",
            "restir reference",
            "restir denoise off",
            "vegetation shadows coarse",
        ] {
            console.execute(&mut engine, &[], command)?;
        }
        console.execute(&mut engine, &[], &format!("light angular-radius {sun} 0"))?;
        let mut gpu = Backend::open()?;
        let mut extractor = SceneExtractor::default();
        let mut capture = |engine: &Engine| {
            let view = extractor.snapshot(
                &engine.world,
                engine.camera,
                [256, 160],
                engine.materials.clone(),
            )?;
            gpu.execute(engine.technique.build(&view)?.compile()?, &engine.tasks)
        };
        let coarse = capture(&engine)?;
        let all = coarse.counters["Coarse shadow instances"];
        assert_eq!(coarse.counters["Detailed shadow instances"], 0);
        console.execute(&mut engine, &[], "vegetation shadows adaptive")?;
        let near = capture(&engine)?;
        let fine = near.counters["Detailed shadow instances"];
        assert!(fine > 0 && fine < all);
        assert_eq!(fine + near.counters["Coarse shadow instances"], all);
        assert!(
            near.counters["Detailed shadow triangles"] + near.counters["Coarse shadow triangles"]
                > coarse.counters["Coarse shadow triangles"]
        );
        let differing = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > 3))
                .count()
        };
        assert!(differing(&near.pixels, &coarse.pixels) > 100);
        console.execute(&mut engine, &[], &format!("light angular-radius {sun} 2"))?;
        let soft = capture(&engine)?;
        assert_eq!(
            soft.counters["Detailed shadow triangles"],
            near.counters["Detailed shadow triangles"]
        );
        assert!(differing(&near.pixels, &soft.pixels) > 100);
        let camera = engine.camera;
        engine.camera.target.x += 2000.;
        let far = capture(&engine)?;
        assert_eq!(far.counters["Detailed shadow instances"], 0);
        assert_eq!(far.counters["Coarse shadow instances"], all);
        engine.camera = camera;
        assert_eq!(
            capture(&engine)?.counters["Detailed shadow instances"],
            fine
        );
        Ok(())
    }
}

#[cfg(test)]
mod mega_tests;
