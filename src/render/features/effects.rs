//! Core procedural GPU water/river surfaces, advection playback clock, and screen-space river reflections.
pub mod river;
pub mod water;

use super::{RenderFeature, RenderFeatureContext};
use crate::{
    rdg::Shader,
    render::{
        self, Atlas, DrawContext, Forward, FrameGraph, Geometry, MaterialPrograms, MotionSource,
        RenderInstance, SceneLayers, Snapshot, SnapshotComponent, SurfaceBuffers, SurfaceInstance,
        Technique, lighting, material_code,
        pipeline::{
            AlgorithmMeta, BlackboardSlot, EffectAlgorithm, EffectStage, RenderAlgorithm,
            RenderModuleKind, composition::SurfaceRoute,
        },
        spirv as spv,
    },
    scene::{Id, Shading, World},
    sim::{SimulationData, SimulationSystem, SystemAccess, SystemContext, SystemOrder},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const SETTING: &str = "lab.surface-effects";
pub const SNAPSHOT: SnapshotComponent = SnapshotComponent::setting(SETTING);
pub const WATER: &str = "Cascade water";
pub const STONE: &str = "Cut stone";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Water,
    River,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub kind: Kind,
    pub time: f64,
}

impl Settings {
    pub fn read(value: &serde_json::Value) -> Result<Self> {
        let s: Self = serde_json::from_value(value.clone())?;
        ensure!(s.time.is_finite() && s.time >= 0., "invalid effect time");
        Ok(s)
    }

    pub fn read_world(world: &World) -> Result<(Id, Self)> {
        let (id, value) = world
            .first_raw_component(SETTING)
            .context("open a water or river scene first")?;
        Ok((id, Self::read(value)?))
    }
}

pub struct RiverReflectorsSlot;
impl BlackboardSlot for RiverReflectorsSlot {
    type Value = Vec<river::Reflector>;
    const NAME: &'static str = "effects.river_reflectors";
}

#[derive(Default)]
pub struct RiverReflectionsEffect;

impl RenderAlgorithm for RiverReflectionsEffect {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "effect.river_reflections",
            label: "River Reflections",
            module: RenderModuleKind::Effect,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.push(Shader::Compute(spv!("river_reflections.comp")));
    }
}

impl EffectAlgorithm for RiverReflectionsEffect {
    fn stage(&self) -> EffectStage {
        EffectStage::Reflections
    }

    fn execute(&self, g: &mut FrameGraph, s: &Snapshot, view: SceneLayers) -> Result<()> {
        if let Some(rivers) = g.blackboard.get::<RiverReflectorsSlot>().cloned() {
            river::reflections(g, s, view, &rivers);
        }
        Ok(())
    }
}

pub struct Playback;

impl SimulationSystem for Playback {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(SETTING),
            after: &[],
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        use SimulationData::Component;
        SystemAccess {
            name: "Effect playback",
            reads: &[Component(SETTING)],
            writes: &[Component(SETTING)],
        }
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        if dt == 0. {
            return Ok(());
        }
        let (id, raw) = cx
            .first_raw_component(SETTING)?
            .context("open a water or river scene first")?;
        let mut s = Settings::read(raw)?;
        s.time += f64::from(dt);
        cx.set_component(id, SETTING, serde_json::to_value(s)?)
    }
}

/// Register procedural water/river/stone shading programs required by `world` (idempotent).
pub fn register_materials(world: &World, programs: &mut MaterialPrograms) -> Result<()> {
    let (_, s) = Settings::read_world(world)?;
    if s.kind != Kind::River {
        programs.register_if_absent(STONE, material_code!("stone_material.comp"))?;
    }
    match s.kind {
        Kind::Water => {
            programs.register_if_absent(WATER, material_code!("water_material.comp"))?;
        }
        Kind::River => {
            programs.register_if_absent(river::WATER, material_code!("river_material.comp"))?;
        }
    }
    Ok(())
}

pub struct Effects;

impl Effects {
    pub fn owns(s: &Snapshot, i: &RenderInstance) -> bool {
        i.material
            .and_then(|id| s.scene.materials.get(&id))
            .is_some_and(
                |m| matches!(&m.shading, Shading::Custom(name) if name == WATER || name == river::WATER),
            )
    }

    pub fn draw(
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &Snapshot,
        i: &RenderInstance,
    ) -> Result<Option<river::Reflector>> {
        let settings = Settings::read(
            s.scene
                .setting(SETTING)
                .context("missing effect settings")?,
        )?;
        let mesh = &s.scene.meshes[&i.mesh].mesh;
        let (rest, faces) = s.scene.mesh_cache.rigid_streams(i.mesh, mesh, g);
        let mut surface =
            SurfaceBuffers::new(rest, faces, (mesh.indices.len() / 3).try_into()?, i.model);
        let mut mat = t.materials.material(s, i, i.model)?;
        let history = s.surface_history(i)?;
        let previous = history.as_ref().and_then(|h| h.previous);
        let old = s
            .temporal
            .as_ref()
            .and_then(|f| f.previous_scene.as_ref())
            .and_then(|scene| scene.setting(SETTING))
            .map(Settings::read)
            .transpose()?;
        let prior = old
            .zip(previous)
            .filter(|(old, _)| old.kind == settings.kind && old.time <= settings.time);
        let previous = prior.map(|(old, p)| (old.time, p.model));
        let (vertices, old_positions) = if settings.kind == Kind::River {
            ensure!(
                mesh.positions.len() == river::VERTICES,
                "unexpected river grid dimensions"
            );
            river::deform(g, rest, settings.time, previous)
        } else {
            ensure!(
                mesh.positions.len() == water::VERTICES,
                "unexpected cascade grid dimensions"
            );
            water::simulate(g, settings.time, previous)
        };
        surface.vertices = vertices;
        g.publish_ray_surface(render::accel::Surface::new(
            surface,
            mat.color,
            mat.params[0],
            true,
            i.material
                .map_or(0, |m| s.scene.routes.material_slots[&m] as u32),
        ));
        let motion = old_positions.map_or(MotionSource::Unavailable, |r| {
            MotionSource::Skinned(r.into())
        });
        mat.tex[3] |= SurfaceInstance::TEMPORAL_REACTIVE;
        let item = t.records.register_scene(
            g,
            &mut t.materials,
            s,
            i,
            mat,
            Geometry {
                vertices: surface.vertex_address(),
                indices: faces,
                clusters: None,
                pages: None,
            },
            history.map(|h| (h, motion)),
        )?;
        render::raster_plain(g, &mut t.targets, s, &surface, item);

        Ok((settings.kind == Kind::River).then_some(river::Reflector {
            id: item + 1,
            surface,
        }))
    }
}

impl Technique for Effects {
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spv!("water_integrate.comp")),
            Shader::Compute(spv!("water_surface.comp")),
            Shader::Compute(spv!("river_surface.comp")),
            Shader::Compute(spv!("river_previous.comp")),
            Shader::Compute(spv!("river_reflections.comp")),
        ]);
    }

    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        let rivers = std::cell::RefCell::new(Vec::new());
        render::build_frame_with_post(
            s,
            Atlas::cached(&s.scene)?,
            |g, t| {
                t.background = 0xff202c38;
                Forward::default().draw_subset(g, t, s, |i| !Self::owns(s, i))?;
                g.geometry.instance_visits += s.scene.instances.len();
                for i in s.scene.instances.iter().filter(|i| Self::owns(s, i)) {
                    if let Some(id) = Self::draw(g, t, s, i)? {
                        rivers.borrow_mut().push(id);
                    }
                }
                Ok(())
            },
            |g, inputs| {
                river::reflections(g, s, inputs, &rivers.borrow());
                Ok(())
            },
            |_, _| Ok(()),
        )
    }
}

/// Core [`RenderFeature`] activating procedural water/river advection, reflections, and playback clock.
pub struct SurfaceEffectsFeature;

impl RenderFeature for SurfaceEffectsFeature {
    fn id(&self) -> &'static str {
        "feature.surface_effects"
    }

    fn snapshot_components(&self) -> &'static [SnapshotComponent] {
        const COMPONENTS: &[SnapshotComponent] = &[SNAPSHOT];
        COMPONENTS
    }

    fn register_materials(&self, world: &World, materials: &mut MaterialPrograms) -> Result<()> {
        if world.first_raw_component(SETTING).is_some() {
            register_materials(world, materials)?;
        }
        Ok(())
    }

    fn install(&self, world: &World, ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        if world.first_raw_component(SETTING).is_none() {
            return Ok(());
        }
        if lighting::enabled_in_world(world, "water") {
            ctx.schedule
                .add_frame_system("effects", Arc::new(Playback))?;
            ctx.geometry.route(
                Arc::new(Effects),
                SurfaceRoute {
                    name: "Surface effects",
                    owns: Effects::owns,
                    draw: |g, targets, s, instance| {
                        if let Some(reflector) = Effects::draw(g, targets, s, instance)? {
                            g.blackboard
                                .get_mut_or_default::<RiverReflectorsSlot>()
                                .push(reflector);
                        }
                        Ok(())
                    },
                },
            );
            ctx.geometry
                .install_effect(Arc::new(RiverReflectionsEffect));
        }
        Ok(())
    }
}
