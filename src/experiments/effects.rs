//! Procedural water and river surface experiments sharing the engine's visibility and material passes.
use crate::experiments::assembly::Registration as SceneModule;
use crate::render::material_code;
struct RiverReflectorsSlot;
impl crate::render::pipeline::BlackboardSlot for RiverReflectorsSlot {
    type Value = Vec<river::Reflector>;
    const NAME: &'static str = "effects.river_reflectors";
}

struct RiverReflectionsEffect;
impl crate::render::pipeline::RenderAlgorithm for RiverReflectionsEffect {
    fn meta(&self) -> crate::render::pipeline::AlgorithmMeta {
        crate::render::pipeline::AlgorithmMeta {
            id: "effect.river_reflections",
            label: "River Reflections",
            module: crate::render::pipeline::RenderModuleKind::Effect,
        }
    }
}
impl crate::render::pipeline::EffectAlgorithm for RiverReflectionsEffect {
    fn stage(&self) -> crate::render::pipeline::EffectStage {
        crate::render::pipeline::EffectStage::Reflections
    }
    fn execute(
        &self,
        g: &mut FrameGraph,
        s: &crate::render::Snapshot,
        view: crate::render::SceneLayers,
    ) -> Result<()> {
        if let Some(rivers) = g.blackboard.get::<RiverReflectorsSlot>().cloned() {
            river::reflections(g, s, view, &rivers);
        }
        Ok(())
    }
}

pub(super) const MODULE: SceneModule = SceneModule {
    root_writers: &[],
    key: SETTING,
    restore: None,
    install: |world, a| {
        a.camera = Some(configure(
            world,
            &mut a.materials,
            &mut a.schedule,
            super::composition::enabled(world, "water"),
        )?);
        if super::composition::enabled(world, "water") {
            a.visibility.route(
                Arc::new(Effects),
                super::composition::SurfaceRoute {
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
            a.visibility
                .install_effect(Arc::new(RiverReflectionsEffect));
        }
        Ok(())
    },
};
use crate::render::FrameGraph;
pub(in crate::experiments) mod river;
#[cfg(test)]
mod tests;
pub(in crate::experiments) mod water;
use crate::{
    engine::{
        Engine, Schedule, SimulationData, SimulationSystem, SystemAccess, SystemContext,
        SystemOrder,
    },
    rdg::Shader,
    render::{
        self, Atlas, Camera, Forward, Geometry, MaterialPrograms, MotionSource, Snapshot,
        SurfaceBuffers, SurfaceInstance, Technique, spirv as spv,
    },
    scene::{Entity, Id, Instance, Material, Mesh, Shading, World},
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const SETTING: &str = "lab.surface-effects";
const WATER: &str = "Cascade water";
const STONE: &str = "Cut stone";

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Water,
    River,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Settings {
    kind: Kind,
    time: f64,
}
impl Settings {
    fn read(value: &serde_json::Value) -> Result<Self> {
        let s: Self = serde_json::from_value(value.clone())?;
        ensure!(s.time.is_finite() && s.time >= 0., "invalid effect time");
        Ok(s)
    }
}
fn settings(world: &World) -> Result<(Id, Settings)> {
    let (id, value) = world
        .first_raw_component(SETTING)
        .context("open a water or river scene first")?;
    Ok((id, Settings::read(value)?))
}
fn mesh(world: &mut World, name: &str, data: Mesh) -> Id {
    world.spawn(Entity {
        name: name.into(),
        mesh: Some(Arc::new(data)),
        ..Default::default()
    })
}
fn material(world: &mut World, name: &str, program: &str, rgb: [f32; 3]) -> Id {
    world.spawn(Entity {
        name: name.into(),
        material: Some(Box::new(Material {
            shading: Shading::Custom(program.into()),
            base_color: [rgb[0], rgb[1], rgb[2], 1.],
            ..Default::default()
        })),
        ..Default::default()
    })
}
fn instance(world: &mut World, name: &str, mesh: Id, material: Id, model: Mat4) -> Id {
    world.spawn(Entity {
        name: name.into(),
        instance: Some(Instance::new(mesh, Some(material))),
        local: model,
        ..Default::default()
    })
}
fn slab(world: &mut World, name: &str, cube: Id, material: Id, center: [f32; 3], size: [f32; 3]) {
    instance(
        world,
        name,
        cube,
        material,
        Mat4::from_translation(center.into()) * Mat4::from_scale(size.into()),
    );
}
fn setup(kind: Kind) -> World {
    let mut world = World::default();
    world.spawn(Entity {
        name: "Effect playback".into(),
        components: [(
            SETTING.into(),
            serde_json::json!(Settings { kind, time: 0. }),
        )]
        .into(),
        ..Default::default()
    });
    world
}
pub fn water() -> Result<World> {
    water::scene()
}

struct Playback;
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
pub fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let (id, mut s) = settings(&engine.world)?;
    s.time = match args.split_whitespace().collect::<Vec<_>>().as_slice() {
        ["restart"] => 0.,
        ["time", v] => v.parse()?,
        _ => bail!("effect restart | effect time SECONDS"),
    };
    ensure!(
        s.time.is_finite() && s.time >= 0.,
        "expected nonnegative finite seconds"
    );
    let world = Arc::make_mut(&mut engine.world);
    world.set_setting(id, SETTING, serde_json::to_value(s)?);
    engine.post.reset();
    Ok(format!("Effect time {:.3} s", s.time))
}

pub(super) fn configure(
    world: &World,
    programs: &mut MaterialPrograms,
    schedule: &mut Schedule,
    active: bool,
) -> Result<Camera> {
    let (_, s) = settings(world)?;
    if s.kind != Kind::River {
        programs.register(STONE, material_code!("stone_material.comp"))?;
    }
    let camera = match s.kind {
        Kind::Water => {
            programs.register(WATER, material_code!("water_material.comp"))?;
            Camera {
                target: Vec3::new(0., 1.23, 0.55),
                distance: 10.9,
                yaw: 0.97,
                pitch: 0.39,
                near_floor: 0.,
            }
        }
        Kind::River => {
            programs.register(river::WATER, material_code!("river_material.comp"))?;
            super::vegetation::camera("river")?
        }
    };
    if active {
        schedule.add_frame_system("effects", Arc::new(Playback))?;
    }
    Ok(camera)
}

pub(super) struct Effects;
impl Effects {
    pub fn owns(s: &Snapshot, i: &render::RenderInstance) -> bool {
        i.material
            .and_then(|id| s.scene.materials.get(&id))
            .is_some_and(
                |m| matches!(&m.shading, Shading::Custom(name) if name == WATER || name == river::WATER),
            )
    }
    pub fn draw(
        g: &mut FrameGraph,
        t: &mut render::DrawContext,
        s: &Snapshot,
        i: &render::RenderInstance,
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
