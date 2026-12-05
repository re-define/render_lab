use crate::render::FrameGraph;
use crate::render::accel::Traversal;
use crate::render::lighting::{
    AddLight, Contribution, Producer, Registration, Signal,
    denoise::{self, Denoise},
    diffuse_gi::{self, DiffuseGi},
};
pub(super) mod geometry;
pub(super) mod graph;
mod ray_scene;
pub mod scene;

use crate::{
    engine::Engine,
    render::{Camera, PosedSurface, Snapshot},
    scene::{Id, World},
};
use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub const SETTING: &str = "lab.restir";
const LIGHT_MAX: u32 = 65536;
static GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u32)]
enum Sampling {
    Uniform,
    Ris,
    Restir,
    Reference,
}

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum LightSource {
    #[default]
    Auto,
    Scene,
    Bank,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Settings {
    #[serde(default)]
    gi: DiffuseGi,
    #[serde(default)]
    gi_revision: u64,
    lights: u32,
    candidates: u32,
    reference_samples: u32,
    ev: f32,
    sampling: Sampling,
    denoise: Denoise,
    #[serde(default)]
    light_source: LightSource,
    #[serde(default)]
    history_stats: bool,
    #[serde(default)]
    rays: RayBackend,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum RayBackend {
    #[default]
    Auto,
    Hardware,
    Inline,
    Software,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gi: DiffuseGi::Direct,
            gi_revision: 0,
            lights: 16384,
            candidates: 16,
            reference_samples: 256,
            ev: 0.,
            sampling: Sampling::Restir,
            denoise: Denoise::Svgf,
            light_source: LightSource::Auto,
            history_stats: false,
            rays: RayBackend::Auto,
        }
    }
}

impl Settings {
    fn resolve_rays(self, caps: crate::rhi::RayCapabilities, mega: bool) -> Result<Traversal> {
        if mega {
            ensure!(
                caps.pipeline && caps.clusters,
                "selected forest clusters require VK_NV_cluster_acceleration_structure and a KHR ray pipeline"
            );
            ensure!(
                matches!(self.rays, RayBackend::Auto | RayBackend::Hardware),
                "selected forest clusters require pipeline traversal; select adaptive geometry for inline or software queries"
            );
            return Ok(Traversal::Pipeline);
        }
        match self.rays {
            // Closest-hit GI uses the pipeline when available; ray queries remain
            // useful for direct occlusion and adapters without a ray pipeline.
            RayBackend::Auto if self.indirect() && caps.pipeline => Ok(Traversal::Pipeline),
            RayBackend::Auto if caps.inline => Ok(Traversal::Inline),
            RayBackend::Auto if caps.pipeline => Ok(Traversal::Pipeline),
            RayBackend::Auto => Ok(Traversal::Software),
            RayBackend::Hardware if !caps.pipeline => {
                bail!("hardware pipeline requires VK_KHR_ray_tracing_pipeline")
            }
            RayBackend::Inline if !caps.inline => {
                bail!("inline traversal requires VK_KHR_ray_query")
            }
            RayBackend::Hardware => Ok(Traversal::Pipeline),
            RayBackend::Inline => Ok(Traversal::Inline),
            RayBackend::Software => Ok(Traversal::Software),
        }
    }

    pub(super) fn selected_rays(
        self,
        caps: crate::rhi::RayCapabilities,
        vegetation: Option<&serde_json::Value>,
    ) -> Result<Traversal> {
        let force_mega = vegetation
            .and_then(|v| v.get("mega_shadows"))
            .and_then(|v| v.as_bool())
            == Some(true);
        let prefer_mega = !force_mega
            && vegetation
                .and_then(|v| v.get("prefer_mega_shadows"))
                .and_then(|v| v.as_bool())
                == Some(true)
            && caps.pipeline
            && caps.clusters
            && matches!(self.rays, RayBackend::Auto | RayBackend::Hardware);
        self.resolve_rays(caps, force_mega || prefer_mega)
    }
    pub(super) fn indirect(self) -> bool {
        self.gi != DiffuseGi::Direct
    }
    pub(super) fn scene_lights(self, s: &Snapshot) -> bool {
        match self.light_source {
            LightSource::Auto => s.scene.lights.present,
            LightSource::Scene => true,
            LightSource::Bank => false,
        }
    }
    fn uses_history(self) -> bool {
        self.sampling == Sampling::Restir
            || self.denoise == Denoise::Svgf
            || matches!(self.gi, DiffuseGi::Single | DiffuseGi::Multi)
    }
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            (1..=LIGHT_MAX).contains(&self.lights),
            "lights must be in 1..={LIGHT_MAX}"
        );
        ensure!(
            (1..=64).contains(&self.candidates),
            "candidates must be in 1..=64"
        );
        ensure!(
            (32..=512).contains(&self.reference_samples),
            "reference samples must be in 32..=512"
        );
        ensure!((-6. ..=6.).contains(&self.ev), "EV must be in [-6, 6]");
        Ok(())
    }
}

pub(super) fn color_revision(raw: &serde_json::Value, composition: u64) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    composition.hash(&mut hash);
    for key in [
        "gi",
        "sampling",
        "denoise",
        "rays",
        "ev",
        "lights",
        "candidates",
        "reference_samples",
        "light_source",
    ] {
        raw.get(key).hash(&mut hash);
    }
    hash.finish()
}

pub(super) fn read(world: &World) -> Result<(Id, Settings)> {
    let (id, raw) = world
        .first_raw_component(SETTING)
        .context("scene has no ReSTIR experiment settings")?;
    Ok((id, decode(raw)?))
}

pub(super) fn decode(raw: &serde_json::Value) -> Result<Settings> {
    let cfg = Settings::deserialize(raw)?;
    cfg.validate()?;
    Ok(cfg)
}

pub(super) fn camera(view: &str) -> Result<Camera> {
    let (target, distance, yaw, pitch) = match view {
        "overview" => ([0., 1.48, -4.25], 13.6, 0.075, 0.14),
        "contact" => ([0.2, 0.85, -1.6], 7.4, 0.48, 0.29),
        _ => bail!("restir camera overview/contact"),
    };
    Ok(Camera {
        target: Vec3::from_array(target),
        distance,
        yaw,
        pitch,
        near_floor: 0.,
    })
}

pub(super) fn open_producer(world: &World, _: &rayon::ThreadPool) -> Result<Box<dyn Producer>> {
    read(world)?;
    Ok(Box::new(Restir::new()))
}
pub(super) fn check_cluster_mode(
    raw: &serde_json::Value,
    caps: crate::rhi::RayCapabilities,
) -> Result<()> {
    decode(raw)?.resolve_rays(caps, true)?;
    Ok(())
}
pub(super) fn validate_device(world: &World, caps: crate::rhi::RayCapabilities) -> Result<()> {
    read(world)?.1.selected_rays(
        caps,
        world
            .first_raw_component(super::vegetation::SETTING)
            .map(|(_, v)| v),
    )?;
    Ok(())
}
pub fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let (id, mut cfg) = read(&engine.world)?;
    let previous_cfg = cfg;
    let words: Vec<_> = args.split_whitespace().collect();
    let mut selected = args;
    match words.as_slice() {
        ["gi", "direct"] => cfg.gi = DiffuseGi::Direct,
        ["gi", "single"] => cfg.gi = DiffuseGi::Single,
        ["gi", "uncached"] => cfg.gi = DiffuseGi::Uncached,
        ["gi", "multi"] => cfg.gi = DiffuseGi::Multi,
        ["uniform"] => cfg.sampling = Sampling::Uniform,
        ["ris"] => cfg.sampling = Sampling::Ris,
        ["reuse"] => cfg.sampling = Sampling::Restir,
        ["rays", "hardware"] => cfg.rays = RayBackend::Hardware,
        ["rays", "status"] => {
            let caps = engine.ray_caps;
            let active = cfg.selected_rays(
                caps,
                engine
                    .world
                    .first_raw_component(super::vegetation::SETTING)
                    .map(|(_, v)| v),
            )?;
            return Ok(format!(
                "requested {:?}, active {active:?}; KHR pipeline {}, inline query {}, NV clusters {}",
                cfg.rays, caps.pipeline, caps.inline, caps.clusters
            ));
        }
        ["rays", "auto"] => cfg.rays = RayBackend::Auto,
        ["rays", "inline"] => cfg.rays = RayBackend::Inline,
        ["rays", "software"] => cfg.rays = RayBackend::Software,
        ["rays", "toggle"] => {
            let vegetation = engine.world.first_raw_component(super::vegetation::SETTING);
            (cfg.rays, selected) = if cfg
                .selected_rays(engine.ray_caps, vegetation.map(|(_, value)| value))?
                != Traversal::Software
            {
                (RayBackend::Software, "rays software")
            } else if !engine.ray_caps.pipeline && engine.ray_caps.inline {
                (RayBackend::Inline, "rays inline")
            } else {
                (RayBackend::Hardware, "rays hardware")
            };
        }
        ["reference"] => cfg.sampling = Sampling::Reference,
        ["denoise", "off"] => cfg.denoise = Denoise::Off,
        ["denoise", "spatial"] => cfg.denoise = Denoise::Spatial,
        ["denoise", "svgf"] => cfg.denoise = Denoise::Svgf,
        ["lights", count] => cfg.lights = count.parse()?,
        ["source", "auto"] => cfg.light_source = LightSource::Auto,
        ["source", "scene"] => cfg.light_source = LightSource::Scene,
        ["source", "bank"] => cfg.light_source = LightSource::Bank,
        ["candidates", count] => cfg.candidates = count.parse()?,
        ["samples", count] => cfg.reference_samples = count.parse()?,
        ["ev", ev] => cfg.ev = ev.parse()?,
        ["history-stats", "on"] => cfg.history_stats = true,
        ["history-stats", "off"] => cfg.history_stats = false,
        ["camera", view] => engine.camera = camera(view)?,
        _ => bail!(
            "restir gi direct/single/multi/uncached · restir rays auto/hardware/inline/software/toggle · restir uniform/ris/reuse/reference · restir denoise off/spatial/svgf · restir source auto/scene/bank · restir lights N · restir candidates N · restir samples N · restir ev EV · restir camera overview/contact · restir history-stats on/off"
        ),
    }
    cfg.validate()?;
    cfg.selected_rays(
        engine.ray_caps,
        engine
            .world
            .first_raw_component(super::vegetation::SETTING)
            .map(|(_, v)| v),
    )?;
    if previous_cfg.gi != cfg.gi {
        cfg.gi_revision = cfg.gi_revision.wrapping_add(1);
    }
    let settings = serde_json::to_value(cfg)?;
    if settings != serde_json::to_value(previous_cfg)? {
        Arc::make_mut(&mut engine.world).set_setting(id, SETTING, settings);
    }
    Ok(format!("restir {selected}"))
}

pub(super) struct Restir {
    lights: crate::render::lights::LightTable,
    generation: u64,
    pub(super) shadow: graph::ShadowCache,
}
impl Restir {
    pub(super) fn new() -> Self {
        Self {
            lights: scene::lights(),
            generation: GENERATION.fetch_add(1, Ordering::Relaxed),
            shadow: Default::default(),
        }
    }
}
pub(crate) const REGISTRATION: Registration = Registration {
    validate_device: Some(validate_device),
    key: SETTING,
    feature: "restir",
    open: open_producer,
    camera: || camera("overview"),
};
impl Producer for Restir {
    fn uses_shadow_rays(&self) -> bool {
        true
    }
    fn needs_motion(&self, s: &Snapshot) -> bool {
        s.scene
            .setting(SETTING)
            .and_then(|v| decode(v).ok())
            .is_some_and(Settings::uses_history)
    }

    fn prepare<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
    ) -> Result<Vec<AddLight<'a>>> {
        let cfg = decode(
            s.scene
                .setting(SETTING)
                .context("missing ReSTIR settings")?,
        )?;
        self.prepare_with(s, surfaces, cfg)
    }
}
impl Restir {
    fn prepare_with<'a>(
        &'a self,
        s: &'a Snapshot,
        surfaces: &[PosedSurface<'_>],
        cfg: Settings,
    ) -> Result<Vec<AddLight<'a>>> {
        let backend = cfg.selected_rays(s.ray_caps, s.scene.setting(super::vegetation::SETTING))?;
        let rigid = (backend == Traversal::Software)
            .then(|| self.shadow.get(&s.scene, surfaces, cfg.indirect()))
            .transpose()?
            .unwrap_or_default();
        Ok(vec![
            AddLight::new(
                "Lighting surfaces",
                &[],
                Signal::Surfaces,
                move |g, inputs, _| {
                    Ok(Contribution::Surfaces(Box::new(graph::receivers(
                        g, s, self, cfg, backend, inputs, rigid,
                    )?)))
                },
            ),
            AddLight::new(
                "Many-light sampling",
                &[Signal::Surfaces],
                Signal::RawDirect,
                move |g, _, products| {
                    Ok(Contribution::RawDirect(graph::sample_direct(
                        g,
                        products.surfaces()?,
                        cfg,
                    )))
                },
            ),
            denoise::stage(cfg.denoise),
            diffuse_gi::stage(s, cfg.gi),
        ])
    }
}
#[cfg(test)]
mod geometry_assets_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{render::MaterialPrograms, rhi::Backend};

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
        let mut materials = MaterialPrograms::default();
        crate::render::lighting::LightStack::register_builtin(&mut materials);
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
            &mut MaterialPrograms::default(),
            &pool,
            super::super::assembly::LIGHT_REGISTRY,
        )?
        .unwrap()
        .0)
    }

    #[test]
    fn declares_the_history_and_shader_dependencies() -> Result<()> {
        let mut snapshot = snapshot()?;
        let technique = Restir {
            lights: scene::lights(),
            generation: 1,
            shadow: Default::default(),
        };
        let active = temporal_technique()?;
        crate::render::post::Sequence::default().assign(Default::default(), &active, &mut snapshot);
        assert_eq!(snapshot.temporal.as_ref().unwrap().jitter, [0.; 2]);
        let plan = graph::build(&snapshot, &technique, Settings::default())?.compile()?;
        let step = |prefix| {
            plan.steps()
                .iter()
                .find(|step| plan.graph().passes[step.index].name.starts_with(prefix))
                .unwrap()
        };
        let temporal = step("ReSTIR: initial");
        let spatial = step("ReSTIR: spatial");
        let shadow = step("Trace one");
        let moments = step("SVGF:");
        let commit = step("Store results");
        let last_filter = step("À-trous denoise step 4");
        let lookup = step("Validate ReSTIR surface");
        assert!(
            lookup
                .parents
                .contains(&step("Resolve visibility motion").index)
        );
        assert!(temporal.parents.contains(&lookup.index));
        assert!(moments.parents.contains(&lookup.index));
        assert!(
            !plan
                .graph()
                .passes
                .iter()
                .any(|p| p.name == "Temporal AA resolve")
        );
        assert!(spatial.parents.contains(&temporal.index));
        assert!(shadow.parents.contains(&spatial.index));
        assert!(moments.parents.contains(&shadow.index));
        assert!(commit.parents.contains(&moments.index));
        assert!(step("Shade PBR").parents.contains(&last_filter.index));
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
        let mut programs = MaterialPrograms::default();
        let active = crate::render::lighting::LightStack::open_with(
            &world,
            &mut programs,
            &pool,
            super::super::assembly::LIGHT_REGISTRY,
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
            (Sampling::Restir, Denoise::Svgf, true, false),
            (Sampling::Restir, Denoise::Svgf, true, true),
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
        let mut materials = MaterialPrograms::default();
        let technique = Restir::new();
        crate::render::lighting::LightStack::register_builtin(&mut materials);
        let materials = Arc::new(materials);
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
        let mut materials = MaterialPrograms::default();
        let technique = Restir::new();
        crate::render::lighting::LightStack::register_builtin(&mut materials);
        let materials = Arc::new(materials);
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
        let technique = Restir {
            lights: scene::lights(),
            generation: 1,
            shadow: Default::default(),
        };
        let restarted = Restir {
            lights: technique.lights.clone(),
            generation: 2,
            shadow: Default::default(),
        };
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
        cfg.sampling = Sampling::Restir;
        cfg.denoise = Denoise::Svgf;
        let cold = draw(&technique, cfg)?;
        let mut warm = None;
        for _ in 0..10 {
            warm = Some(draw(&technique, cfg)?);
        }
        let warm = warm.unwrap();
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
        assert!(error(&warm.pixels) < error(&uniform.pixels) / 3);
        assert_ne!(cold.pixels, warm.pixels);
        let reset = draw(&restarted, cfg)?;
        assert_eq!(
            cold.pixels, reset.pixels,
            "scene setup must reset the GPU history"
        );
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
        let mut materials = MaterialPrograms::default();
        static TEST_LIGHTS: &[crate::render::lighting::Registration] =
            &[REGISTRATION, ibl::REGISTRATION];
        let (technique, camera) =
            LightStack::open_with(&world, &mut materials, &pool, TEST_LIGHTS)?.unwrap();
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
}
