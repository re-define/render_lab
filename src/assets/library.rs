//! Stable model identities shared by scene builders and the offline library cook.
use crate::{experiments::vegetation, import, scene::World};
use anyhow::Result;
use std::path::Path;

#[derive(Clone, Copy)]
pub struct Model {
    pub id: &'static str,
    pub source: &'static str,
}
impl Model {
    pub fn path(self) -> &'static Path {
        Path::new(self.source)
    }
    pub fn load(self) -> Result<World> {
        let mut world = World::default();
        import::import(&mut world, self.path())?;
        Ok(world)
    }
}
pub const SILVER_WOLF: Model = Model {
    id: "silver-wolf",
    source: "assets/characters/silver-wolf/scene.gltf",
};
pub const DRAGON: Model = Model {
    id: "dragon",
    source: "assets/scenes/dragon/dragon_core.gltf",
};
pub const MODERN_HALL: Model = Model {
    id: "modern-hall",
    source: "assets/scenes/modern-hall/modern_hall_core.gltf",
};
pub const CORNELL_BOX: Model = Model {
    id: "cornell-box",
    source: "assets/scenes/cornell-box/cornell_box_core.gltf",
};

pub use vegetation::library::{Plant, plants};
pub const MODELS: [Model; 4] = [SILVER_WOLF, DRAGON, MODERN_HALL, CORNELL_BOX];
pub use vegetation::limestone;

type Primitive = (&'static str, fn() -> crate::scene::Mesh);
pub const PRIMITIVES: [Primitive; 2] = [
    ("unit-box", super::primitives::cube),
    ("unit-sphere", || super::primitives::sphere(24, 12)),
];
pub fn mesh_scene(name: &str, mesh: crate::scene::Mesh) -> World {
    use crate::scene::{Entity, Instance, Material};
    let mut world = World::default();
    let mesh = world.spawn(Entity {
        name: name.into(),
        mesh: Some(mesh.into()),
        ..Default::default()
    });
    let material = world.spawn(Entity {
        material: Some(Material::default()),
        ..Default::default()
    });
    world.spawn(Entity {
        name: name.into(),
        instance: Some(Instance::new(mesh, Some(material))),
        ..Default::default()
    });
    world
}
