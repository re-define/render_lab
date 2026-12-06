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
