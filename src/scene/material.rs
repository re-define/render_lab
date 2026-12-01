//! The visible shading program and the physical surface share a stable material identity.
use super::*;
/// Texture addressing and channels for the physical surface, independent of the visible shader.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PbrMap {
    /// glTF metallic-roughness texture, normalized UV coordinates with repeat addressing.
    MetallicRoughness(Id),
    /// Discrete surface tags in UV.x. Row zero is sRGB albedo, row one is linear G/B roughness/metallic.
    SurfacePalette(Id),
}
impl PbrMap {
    pub(crate) fn texture(self) -> Id {
        match self {
            Self::MetallicRoughness(id) | Self::SurfacePalette(id) => id,
        }
    }
    #[cfg(test)]
    pub(crate) fn remap(&mut self, lookup: impl FnOnce(Id) -> Id) {
        let (Self::MetallicRoughness(id) | Self::SurfacePalette(id)) = self;
        *id = lookup(*id);
    }
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    #[serde(default)]
    pub shading: Shading,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub texture: Option<Id>,
    /// Optional texture inputs to the shared physical surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pbr_map: Option<PbrMap>,
    #[serde(default, skip_serializing_if = "GiHitMaterial::is_default")]
    pub gi_hit: GiHitMaterial,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            shading: Shading::Pbr,
            base_color: [0.75, 0.76, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            pbr_map: None,
            gi_hit: Default::default(),
            texture: None,
        }
    }
}
#[derive(Debug, Default, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Shading {
    #[default]
    Pbr,
    Toon,
    Custom(String),
}

impl Material {
    pub(super) fn validate(&self, world: &World) -> Result<()> {
        ensure!(
            self.base_color.iter().all(|v| v.is_finite() && *v >= 0.)
                && [self.metallic, self.roughness]
                    .iter()
                    .all(|v| (0.0..=1.).contains(v)),
            "invalid PBR parameters"
        );
        if let Some(id) = self.texture {
            ensure!(
                world.entities.get(&id).is_some_and(|e| e.texture.is_some()),
                "missing texture {id}"
            );
        }
        if let Some(map) = self.pbr_map {
            let t = map.texture();
            let tex = world
                .entities
                .get(&t)
                .and_then(|e| e.texture.as_ref())
                .with_context(|| format!("missing PBR texture {t}"))?;
            ensure!(
                !matches!(map, PbrMap::SurfacePalette(_)) || tex.height == 2,
                "a PBR surface palette must have two rows"
            );
        }
        self.gi_hit.validate(world)
    }
}
