//! Procedural water/river demo scenes, demo camera, and console commands.
//!
//! The core GPU water/river geometry, advection clock, and screen-space reflection
//! feature live in [`crate::render::features::effects`].
pub(in crate::experiments) mod river;
#[cfg(test)]
mod tests;
pub(in crate::experiments) mod water;

use crate::experiments::assembly::Registration as SceneModule;
#[cfg(test)]
use crate::render::FrameGraph;
pub use crate::render::features::effects::{Effects, Kind, SETTING, STONE, Settings, WATER};
use crate::{
    engine::Engine,
    render::Camera,
    scene::{Entity, Id, Instance, Material, Mesh, Shading, World},
};
#[cfg(test)]
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use glam::{Mat4, Vec3};
use std::sync::Arc;

pub(super) const MODULE: SceneModule = SceneModule {
    root_writers: &[],
    key: SETTING,
    restore: None,
    install: |world, a| {
        let (_, s) = Settings::read_world(world)?;
        a.camera = Some(match s.kind {
            Kind::Water => Camera {
                target: Vec3::new(0., 1.23, 0.55),
                distance: 10.9,
                yaw: 0.97,
                pitch: 0.39,
                near_floor: 0.,
            },
            Kind::River => river::camera("river"),
        });
        Ok(())
    },
};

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

pub fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let (id, mut s) = Settings::read_world(&engine.world)?;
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
