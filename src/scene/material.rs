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
    pub(crate) fn remap(&mut self, lookup: impl FnOnce(Id) -> Id) {
        let (Self::MetallicRoughness(id) | Self::SurfacePalette(id)) = self;
        *id = lookup(*id);
    }
}
/// Coverage of the visible surface. Alpha is the product of the factor and texture alpha.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    #[default]
    Opaque,
    Mask {
        cutoff: f32,
    },
    Blend,
}

/// UV selection relative to the primitive's primary (base color) channel.
#[derive(Clone, Copy, Default, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SurfaceMaps {
    pub normal: Option<Id>,
    pub normal_scale: Option<f32>,
    pub emissive: Option<Id>,
    pub emission: [f32; 3],
    /// Fraction of diffuse light scattered through a thin surface, from zero to one.
    pub diffuse_transmission: f32,
    pub secondary_mr: bool,
    pub secondary_normal: bool,
    pub secondary_emissive: bool,
}
impl SurfaceMaps {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    #[serde(default)]
    pub shading: Shading,
    #[serde(default)]
    pub ink: bool,
    #[serde(default, skip_serializing_if = "SurfaceMaps::is_default")]
    pub surface: SurfaceMaps,
    pub base_color: [f32; 4],
    #[serde(default)]
    pub alpha_mode: AlphaMode,
    pub metallic: f32,
    pub roughness: f32,
    pub texture: Option<Id>,
    /// Optional texture inputs to the shared physical surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pbr_map: Option<PbrMap>,
    #[serde(default, skip_serializing_if = "GiHitMaterial::is_default")]
    pub gi_hit: GiHitMaterial,
}

/// Defaults and the shader/coverage contract shared by material instances.
pub type MaterialDefinition = Material;

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MaterialParameters {
    pub base_color: Option<[f32; 4]>,
    pub metallic: Option<f32>,
    pub roughness: Option<f32>,
    pub diffuse_transmission: Option<f32>,
    pub texture: Option<Id>,
    pub pbr_map: Option<PbrMap>,
    pub normal: Option<Id>,
    pub emissive: Option<Id>,
    pub normal_scale: Option<f32>,
    pub emission: Option<[f32; 3]>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialInstance {
    pub definition: Id,
    #[serde(default)]
    pub parameters: MaterialParameters,
}
impl MaterialInstance {
    pub fn resolve(&self, definition: &MaterialDefinition) -> Material {
        let p = &self.parameters;
        let mut m = definition.clone();
        m.base_color = p.base_color.unwrap_or(m.base_color);
        m.roughness = p.roughness.unwrap_or(m.roughness);
        m.metallic = p.metallic.unwrap_or(m.metallic);
        m.texture = p.texture.or(m.texture);
        m.pbr_map = p.pbr_map.or(m.pbr_map);
        m.surface.diffuse_transmission = p
            .diffuse_transmission
            .unwrap_or(m.surface.diffuse_transmission);
        m.surface.emission = p.emission.unwrap_or(m.surface.emission);
        m.surface.normal = p.normal.or(m.surface.normal);
        m.surface.emissive = p.emissive.or(m.surface.emissive);
        m.surface.normal_scale = p.normal_scale.or(m.surface.normal_scale);
        m
    }
}

impl Entity {
    pub(crate) fn has_material(&self) -> bool {
        self.material.is_some() || self.material_instance.is_some()
    }
    pub(crate) fn resolved_material<'a>(
        &'a self,
        world: &World,
    ) -> Result<Option<std::borrow::Cow<'a, Material>>> {
        match (&self.material, &self.material_instance) {
            (Some(m), None) => Ok(Some(std::borrow::Cow::Borrowed(m.as_ref()))),
            (None, Some(i)) => {
                let parent = world
                    .entities
                    .get(&i.definition)
                    .filter(|e| e.material_instance.is_none())
                    .and_then(|e| e.material.as_deref())
                    .with_context(|| format!("missing material definition {}", i.definition))?;
                Ok(Some(std::borrow::Cow::Owned(i.resolve(parent))))
            }
            (None, None) => Ok(None),
            _ => anyhow::bail!("a material cannot be both a definition and an instance"),
        }
    }
}

impl Default for Material {
    fn default() -> Self {
        Self {
            shading: Shading::Pbr,
            ink: false,
            surface: Default::default(),
            base_color: [0.75, 0.76, 0.8, 1.0],
            alpha_mode: AlphaMode::Opaque,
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
    /// Shadow backends currently accept solid triangle casters. Preserve solid masks
    /// and omit fractional coverage to avoid casting the full silhouette of glass.
    pub(crate) fn solid_caster(&self) -> bool {
        match self.alpha_mode {
            AlphaMode::Opaque => true,
            AlphaMode::Mask { cutoff } => {
                cutoff == 0. || (self.texture.is_none() && self.base_color[3] >= cutoff)
            }
            AlphaMode::Blend => false,
        }
    }

    pub(super) fn validate(&self, world: &World) -> Result<()> {
        if let AlphaMode::Mask { cutoff } = self.alpha_mode {
            ensure!(cutoff.is_finite() && cutoff >= 0., "invalid alpha cutoff");
        }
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
        let s = &self.surface;
        ensure!(
            (0.0..=1.).contains(&s.diffuse_transmission)
                && s.normal_scale.is_none_or(f32::is_finite)
                && s.emission.iter().all(|v| v.is_finite() && *v >= 0.),
            "invalid material surface factors"
        );
        for id in [s.normal, s.emissive].into_iter().flatten() {
            ensure!(
                world.entities.get(&id).is_some_and(|e| e.texture.is_some()),
                "missing surface texture {id}"
            );
        }
        self.gi_hit.validate(world)
    }
}
