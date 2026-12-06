use super::*;
use crate::{
    rdg::*,
    render::{
        Atlas, DrawContext, Forward, FrameGraph, MaterialId, Snapshot, Technique,
        build_frame_with_post, material_code, spirv,
    },
};
use glam::Mat4;

#[derive(Default)]
pub struct Cartoon {}
impl Cartoon {
    pub fn register(materials: &mut crate::render::MaterialPrograms) -> Result<()> {
        if materials.bin(&Shading::Custom(PROGRAM.into())).is_err() {
            materials.register(PROGRAM, material_code!("character.comp"))?;
        }
        Ok(())
    }
}

impl Cartoon {
    pub(in crate::experiments) fn draw(
        &self,
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &Snapshot,
        mut surfaces: Vec<crate::render::PosedSurface<'_>>,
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
        let mut draws = crate::render::OrdinaryDrawList::default();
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
    pub(in crate::experiments) fn overlay(
        g: &mut FrameGraph,
        s: &Snapshot,
        display: crate::render::DisplayLayers,
    ) -> Result<()> {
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
            |g, display| {
                Self::overlay(g, s, display)?;
                crate::experiments::draw_visibility_overlays(g, s, display.ids, display.color)
            },
        )
    }
}
