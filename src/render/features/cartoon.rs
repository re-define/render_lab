//! Character cel shading, 7-tile face SDF shadows, and multi-mode silhouette outlines.
use super::{RenderFeature, RenderFeatureContext};
use crate::{
    rdg::Shader,
    render::{
        Atlas, DisplayLayers, DrawContext, Forward, FrameGraph, MaterialId, MaterialPrograms,
        OrdinaryDrawList, PosedSurface, Snapshot, SnapshotComponent, SnapshotValue, Technique,
        build_frame_with_post, material_code, spirv,
    },
    scene::{Edge, Id, Mesh, Shading, Texture, World},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

pub const SETTING: &str = "lab.cartoon";
pub const PROGRAM: &str = "Character cel pixels";
pub const SDF_SIZE: u32 = 128;
const STYLE_FILE: &str = include_str!("../../../config/toon.json");

pub const SNAPSHOT: SnapshotComponent = SnapshotComponent {
    extract: Some(|context| {
        let head = context
            .raw()
            .get("head")
            .and_then(serde_json::Value::as_u64);
        Ok(head
            .and_then(|id| context.transform(id))
            .map(|m| Arc::new(m) as SnapshotValue))
    }),
    ..SnapshotComponent::setting(SETTING)
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Outline {
    Off,
    Image,
    Hull,
    Quad,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutlineDepth {
    pub image_relative_step: f32,
    pub geometry_bias_ndc: f32,
}

/// Old saved scenes predate these fields and used the original shader defaults.
pub fn legacy_outline_depth() -> OutlineDepth {
    OutlineDepth {
        image_relative_step: 0.023,
        geometry_bias_ndc: 0.000002,
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Style {
    pub outline: Outline,
    pub width: f32,
    pub azimuth: f32,
    pub threshold: f32,
    pub face_shadow: bool,
    #[serde(default = "legacy_outline_depth")]
    pub outline_depth: OutlineDepth,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Settings {
    #[serde(flatten)]
    pub style: Style,
    pub head: Id,
    pub face_material: Id,
    pub sdf: Id,
}

pub fn default_style() -> Result<Style> {
    crate::config::module("toon.json", STYLE_FILE)
}

impl Settings {
    pub fn read(world: &World) -> Result<(Id, Self)> {
        let (id, value) = world
            .first_raw_component(SETTING)
            .context("open the toon experiment first")?;
        Ok((id, Self::decode(value)?))
    }

    pub fn decode(value: &serde_json::Value) -> Result<Self> {
        let settings = Self::deserialize(value)?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.25..=8.).contains(&self.style.width),
            "outline width must be 0.25–8 pixels"
        );
        ensure!(
            (-1.0..=1.).contains(&self.style.threshold),
            "cel threshold must be between -1 and 1"
        );
        ensure!(self.style.azimuth.is_finite(), "light angle must be finite");
        ensure!(
            (0.0..=1.0).contains(&self.style.outline_depth.image_relative_step)
                && (0.0..=1.0).contains(&self.style.outline_depth.geometry_bias_ndc),
            "outline depth threshold and reverse-Z bias must be in 0..=1"
        );
        Ok(())
    }
}

/// A composed environment can retain facial shading without outlining the entire visibility buffer.
pub fn disable_image_outline(world: &mut World) -> Result<()> {
    let (id, mut settings) = Settings::read(world)?;
    if settings.style.outline == Outline::Image {
        settings.style.outline = Outline::Off;
        world.set_setting(id, SETTING, serde_json::to_value(settings)?);
    }
    Ok(())
}

/// Generate signed Euclidean distances to seven cheek/nose shadow contours
/// in the character's face UV island. Positive distance denotes the lit side.
pub fn face_sdf() -> Texture {
    let phases = [-0.16, 0.10, 0.29, 0.50, 0.71, 0.90, 1.16];
    let profile = [
        (0., 0.),
        (0.29, -0.02),
        (0.38, 0.02),
        (0.445, 0.04),
        (0.469, -0.07),
        (0.49, 0.015),
        (0.57, 0.045),
        (0.67, 0.02),
        (0.79, -0.04),
        (1., 0.),
    ];
    let mut rgba = vec![0; (7 * SDF_SIZE * SDF_SIZE * 4) as usize];
    for (tile, center) in phases.iter().enumerate() {
        let shape = (std::f32::consts::PI * tile as f32 / 6.).sin();
        let contour = profile.map(|(v, offset)| Vec2::new(center + shape * offset, v));
        for y in 0..SDF_SIZE {
            let v = (y as f32 + 0.5) / SDF_SIZE as f32;
            let edge = contour.windows(2).find(|s| v <= s[1].y).unwrap();
            let boundary = edge[0]
                .lerp(edge[1], (v - edge[0].y) / (edge[1].y - edge[0].y))
                .x;
            for x in 0..SDF_SIZE {
                let uv = Vec2::new((x as f32 + 0.5) / SDF_SIZE as f32, v);
                let distance = contour
                    .windows(2)
                    .map(|s| {
                        let line = s[1] - s[0];
                        let t = ((uv - s[0]).dot(line) / line.length_squared()).clamp(0., 1.);
                        uv.distance(s[0] + line * t)
                    })
                    .fold(f32::INFINITY, f32::min);
                let value = ((0.5 + (uv.x - boundary).signum() * distance).clamp(0., 1.) * 255.)
                    .round() as u8;
                let at = 4 * ((y * 7 + tile as u32) * SDF_SIZE + x) as usize;
                rgba[at..at + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
    }
    Texture {
        width: 7 * SDF_SIZE,
        height: SDF_SIZE,
        rgba,
    }
}

/// UV and normal seams can split one geometric edge into several index
/// edges. Weld positions only when their skinning influences also agree.
pub fn silhouette_edges(mesh: &Mesh) -> Vec<Edge> {
    let mut shared = BTreeMap::new();
    let canonical: Vec<_> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let joints = mesh.joints.get(i).copied().unwrap_or_default();
            let weights = mesh.weights.get(i).copied().unwrap_or_default();
            let mut influences = std::array::from_fn::<_, 4, _>(|j| {
                if weights[j] == 0. {
                    (0, 0)
                } else {
                    (joints[j], weights[j].to_bits())
                }
            });
            influences.sort_unstable();
            *shared
                .entry((p.map(|v| if v == 0. { 0 } else { v.to_bits() }), influences))
                .or_insert(i as u32)
        })
        .collect();
    let mut edges = BTreeMap::<[u32; 2], Vec<u32>>::new();
    for (face, tri) in mesh.indices.chunks_exact(3).enumerate() {
        let v = [
            canonical[tri[0] as usize],
            canonical[tri[1] as usize],
            canonical[tri[2] as usize],
        ];
        if v[0] == v[1] || v[1] == v[2] || v[2] == v[0] {
            continue;
        }
        for j in 0..3 {
            let mut ends = [v[j], v[(j + 1) % 3]];
            ends.sort_unstable();
            edges.entry(ends).or_default().push(face as u32);
        }
    }
    edges
        .into_iter()
        .map(|(vertices, faces)| Edge { vertices, faces })
        .collect()
}

#[derive(Default)]
pub struct Cartoon {}

impl Cartoon {
    pub fn register(materials: &mut MaterialPrograms) -> Result<()> {
        materials.register_if_absent(PROGRAM, material_code!("character.comp"))?;
        Ok(())
    }

    pub(crate) fn draw(
        &self,
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &Snapshot,
        mut surfaces: Vec<PosedSurface<'_>>,
    ) -> Result<()> {
        g.material.scene_ink = true;
        let cfg = Settings::decode(
            s.scene
                .setting(SETTING)
                .context("open the toon experiment first")?,
        )?;
        let azimuth = cfg.style.azimuth.to_radians();
        let light = Vec3::new(azimuth.sin(), 0.45, azimuth.cos()).normalize();
        let bin = s.materials.bin(&Shading::Custom(PROGRAM.into()))?;
        let head = s
            .scene
            .derived::<Mat4>(SETTING)
            .context("missing head joint")?;
        let local = head.inverse().transform_vector3(light);
        let signed_angle = local.x.atan2(local.z) / std::f32::consts::PI;
        let sdf = t
            .materials
            .texture_region(cfg.sdf)
            .context("missing face SDF texture")?;
        ensure!(
            sdf[1] == 7 * sdf[2] && sdf[2] > 0,
            "face SDF requires seven square tiles"
        );
        let mut outlines = vec![];
        let mut draws = OrdinaryDrawList::default();
        let mut meta = Vec::with_capacity(surfaces.len());
        for surface in &mut surfaces {
            let i = surface.instance;
            let mut obj = t.materials.material(s, i, Mat4::IDENTITY)?;
            let cartoon = obj.routing[0] == bin;
            let ink = i.appearance.style.is_none()
                && i.appearance
                    .ink_enabled(obj.tex[3] & (1 << 16) != 0 || i.outline);
            if ink && cfg.style.outline == Outline::Quad {
                surface.keep_source_topology();
            }
            if cartoon {
                obj.params[2..].copy_from_slice(&[azimuth, cfg.style.threshold]);
                if cfg.style.face_shadow && i.material == Some(MaterialId(cfg.face_material)) {
                    obj.routing[1..].copy_from_slice(&[sdf[0], signed_angle.to_bits(), sdf[2]]);
                }
            }
            meta.push((obj, ink));
        }
        crate::render::geometry::reserve_skinned_batches(g, s, &mut surfaces)?;
        for (surface, (obj, ink)) in surfaces.into_iter().zip(meta) {
            let mesh = surface.instance.mesh;
            if let Some(surface) = surface.draw(g, t, s, obj, &mut draws)?
                && ink
                && matches!(cfg.style.outline, Outline::Hull | Outline::Quad)
            {
                outlines.push((mesh, surface));
            }
        }
        draws.emit(g, &mut t.targets, s)?;
        if !outlines.is_empty() {
            let view = crate::render::outline::view(
                g,
                s,
                cfg.style.width,
                cfg.style.outline_depth.geometry_bias_ndc,
            );
            for surface in outlines {
                crate::render::outline::draw(
                    g,
                    &t.targets,
                    view,
                    s,
                    surface,
                    if cfg.style.outline == Outline::Hull {
                        crate::scene::InkStyle::Hull
                    } else {
                        crate::scene::InkStyle::Quad
                    },
                )?;
            }
        }
        Ok(())
    }

    pub fn overlay(g: &mut FrameGraph, s: &Snapshot, display: DisplayLayers) -> Result<()> {
        let cfg = Settings::decode(
            s.scene
                .setting(SETTING)
                .context("open the toon experiment first")?,
        )?;
        if cfg.style.outline == Outline::Image {
            display.ink(
                g,
                cfg.style.width,
                cfg.style.outline_depth.image_relative_step,
                crate::render::pipeline::InkFilter::Scene,
            );
        }
        Ok(())
    }
}

impl Technique for Cartoon {
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        Forward::prewarm_visibility_shaders(shaders);
        shaders.extend([
            Shader::Compute(spirv!("outline_image.comp")),
            Shader::Mesh(spirv!("outline_hull.mesh"), spirv!("visibility.frag")),
            Shader::Mesh(spirv!("outline_quad.mesh"), spirv!("visibility.frag")),
        ]);
    }

    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        build_frame_with_post(
            s,
            Atlas::cached(&s.scene)?,
            |g, t| {
                g.geometry.instance_visits += s.scene.instances.len();
                t.background = 0xffe4e5eb;
                self.draw(g, t, s, Forward::default().posed_surfaces(s, |_| true)?)
            },
            |_, _| Ok(()),
            |g, display| Self::overlay(g, s, display),
        )
    }
}

/// Core [`RenderFeature`] activating character cel shading, face SDF, and outlines from `lab.cartoon`.
pub struct CartoonFeature;

impl RenderFeature for CartoonFeature {
    fn id(&self) -> &'static str {
        "feature.cartoon"
    }

    fn snapshot_components(&self) -> &'static [SnapshotComponent] {
        const COMPONENTS: &[SnapshotComponent] = &[SNAPSHOT];
        COMPONENTS
    }

    fn register_materials(&self, world: &World, materials: &mut MaterialPrograms) -> Result<()> {
        if world.first_raw_component(SETTING).is_some() {
            Cartoon::register(materials)?;
        }
        Ok(())
    }

    fn install(&self, world: &World, ctx: &mut RenderFeatureContext<'_>) -> Result<()> {
        if world.first_raw_component(SETTING).is_none() {
            return Ok(());
        }
        let cartoon = Arc::new(Cartoon::default());
        ctx.geometry.ordinary(
            cartoon.clone(),
            Box::new(move |g, t, s, surfaces| cartoon.draw(g, t, s, surfaces)),
        )?;
        ctx.geometry.add_display_overlay(Cartoon::overlay);
        Ok(())
    }
}
