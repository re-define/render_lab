//! Stable model identities shared by scene builders.
use std::path::Path;

#[derive(Clone, Copy)]
pub struct Model {
    pub source: &'static str,
}

impl Model {
    pub fn path(self) -> &'static Path {
        Path::new(self.source)
    }
}

pub const SILVER_WOLF: Model = Model {
    source: "assets/characters/silver-wolf/scene.gltf",
};
pub const DRAGON: Model = Model {
    source: "assets/scenes/dragon/dragon_core.gltf",
};
pub const MODERN_HALL: Model = Model {
    source: "assets/scenes/modern-hall/modern_hall_core.gltf",
};

/// Merge the four high-detail Stanford Dragon submeshes from `dragon_core.gltf` into a single `Mesh`.
pub fn dragon_mesh() -> anyhow::Result<crate::scene::Mesh> {
    let mut imported = crate::scene::World::default();
    crate::import::import(&mut imported, DRAGON.path())?;
    let mut mesh = crate::scene::Mesh {
        positions: vec![],
        normals: vec![],
        uv: vec![],
        indices: vec![],
        joints: vec![],
        weights: vec![],
    };
    for e in imported
        .entities
        .values()
        .filter(|e| e.name.ends_with("_Dragon"))
    {
        if let Some(part) = &e.mesh {
            let base = mesh.positions.len() as u32;
            mesh.positions.extend_from_slice(&part.positions);
            mesh.normals.extend_from_slice(&part.normals);
            mesh.uv.extend_from_slice(&part.uv);
            mesh.indices.extend(part.indices.iter().map(|i| i + base));
        }
    }
    anyhow::ensure!(
        !mesh.indices.is_empty(),
        "dragon primitives missing from glTF"
    );
    Ok(mesh)
}
