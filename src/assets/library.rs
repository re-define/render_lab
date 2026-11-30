//! Stable model identities shared by scene builders.
use std::path::Path;

#[derive(Clone, Copy)]
pub(crate) struct Model {
    pub source: &'static str,
}

impl Model {
    pub fn path(self) -> &'static Path {
        Path::new(self.source)
    }
}

pub(crate) const SILVER_WOLF: Model = Model {
    source: "assets/characters/silver-wolf/scene.gltf",
};
pub(crate) const DRAGON: Model = Model {
    source: "assets/scenes/dragon/dragon_core.gltf",
};
pub(crate) const MODERN_HALL: Model = Model {
    source: "assets/scenes/modern-hall/modern_hall_core.gltf",
};
