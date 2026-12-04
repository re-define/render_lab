use super::*;
use crate::{
    rdg::*,
    render::{
        Atlas, DrawContext, Forward, FrameGraph, MaterialId, MeshId, Snapshot, SurfaceBuffers,
        Technique, build_frame_with_post, material_code, spirv,
    },
};
use glam::Mat4;
use std::sync::Mutex;

struct UploadedEdges {
    source: Arc<Vec<Edge>>,
    edges: Arc<[u8]>,
    incidence: Arc<[u8]>,
}
impl UploadedEdges {
    fn new(source: Arc<Vec<Edge>>) -> Result<Self> {
        let mut records = Vec::with_capacity(source.len());
        let mut incidence = Vec::new();
        for e in source.iter() {
            records.push([
                e.vertices[0],
                e.vertices[1],
                incidence.len().try_into()?,
                e.faces.len().try_into()?,
            ]);
            incidence.extend_from_slice(&e.faces);
        }
        Ok(Self {
            source,
            edges: bytemuck::cast_slice(&records).into(),
            incidence: bytemuck::cast_slice(&incidence).into(),
        })
    }
}

#[derive(Default)]
pub struct Cartoon {
    edges: Mutex<BTreeMap<MeshId, UploadedEdges>>,
}
impl Cartoon {
    pub fn register(materials: &mut crate::render::MaterialPrograms) -> Result<()> {
        if materials.bin(&Shading::Custom(PROGRAM.into())).is_err() {
            materials.register(PROGRAM, material_code!("character.comp"))?;
        }
        Ok(())
    }
    fn draw_outline(
        &self,
        g: &mut FrameGraph,
        t: &crate::render::visibility::VisibilityTargets,
        view: Resource,
        s: &Snapshot,
        (mesh, surface): (MeshId, SurfaceBuffers),
        mode: Outline,
    ) -> Result<()> {
        use Access::Mesh as M;
        let model = g.input(
            "Outline instance transform",
            bytemuck::bytes_of(&surface.model.to_cols_array()).to_vec(),
        );
        let mut bindings = vec![
            (surface.vertices, M),
            (surface.faces, M),
            (view, M),
            (model, M),
        ];
        let (name, shader, count): (&str, &'static [u8], u32) = match mode {
            Outline::Hull => (
                "Normal-extruded backfaces",
                spirv!("outline_hull.mesh"),
                surface.count,
            ),
            Outline::Quad => {
                let Some(topology) = s.scene.meshes[&mesh].topology.as_ref() else {
                    return Ok(());
                };
                if topology.is_empty() {
                    return Ok(());
                }
                let mut cache = self.edges.lock().unwrap();
                if !cache
                    .get(&mesh)
                    .is_some_and(|entry| Arc::ptr_eq(&entry.source, topology))
                {
                    cache.insert(mesh, UploadedEdges::new(topology.clone())?);
                }
                let entry = &cache[&mesh];
                for (name, data) in [
                    ("Silhouette edges", &entry.edges),
                    ("Incident faces", &entry.incidence),
                ] {
                    bindings.push((
                        g.resource(
                            name,
                            Storage::Buffer {
                                bytes: data.len(),
                                initial: Some(data.clone()),
                            },
                        ),
                        M,
                    ));
                }
                (
                    "Degenerate edge quads",
                    spirv!("outline_quad.mesh"),
                    topology.len().try_into()?,
                )
            }
            _ => return Ok(()),
        };
        let groups = count.div_ceil(32);
        g.pass_in(
            PassPhase::Overlay,
            name,
            Op::Draw {
                program: Dispatch {
                    shader: Shader::Mesh(shader, spirv!("visibility.frag")),
                    bindings,
                    push: bytemuck::bytes_of(&[count, surface.vertex_offset]).to_vec(),
                },
                color: t.ids,
                depth: t.depth,
                clear: false,
                count: DrawCount::Mesh([groups.min(32768), groups.div_ceil(32768), 1]),
            },
        );
        Ok(())
    }
}

impl Cartoon {
    pub(in crate::experiments) fn draw(
        &self,
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &Snapshot,
        surfaces: Vec<crate::render::PosedSurface<'_>>,
    ) -> Result<()> {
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
        for mut surface in surfaces {
            let i = surface.instance;
            let mut obj = t.materials.material(s, i, Mat4::IDENTITY)?;
            let cartoon = obj.routing[0] == bin;
            if cartoon && cfg.style.outline == Outline::Quad {
                surface.keep_source_topology();
            }
            if cartoon {
                obj.params[2..].copy_from_slice(&[azimuth, cfg.style.threshold]);
                if cfg.style.face_shadow && i.material == Some(MaterialId(cfg.face_material)) {
                    obj.routing[1..].copy_from_slice(&[sdf[0], signed_angle.to_bits(), sdf[2]]);
                }
            }
            if let Some(surface) = surface.draw(g, t, s, obj, &mut draws)?
                && cartoon
                && matches!(cfg.style.outline, Outline::Hull | Outline::Quad)
            {
                outlines.push((i.mesh, surface));
            }
        }
        draws.emit(g, &mut t.targets, s)?;
        if !outlines.is_empty() {
            let mut camera = s.view_projection().to_cols_array().to_vec();
            camera.extend(s.camera.eye().extend(1.).to_array());
            camera.extend([
                s.extent[0] as f32,
                s.extent[1] as f32,
                cfg.style.width,
                cfg.style.outline_depth.geometry_bias_ndc,
            ]);
            let view = g.input("Outline view", bytemuck::cast_slice(&camera).to_vec());
            for surface in outlines {
                self.draw_outline(g, &t.targets, view, s, surface, cfg.style.outline)?;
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
            let [w, h] = g.output_extent();
            // Descriptor indices take 12 bytes. The following uvec2 is 8-byte aligned.
            let push = bytemuck::bytes_of(&[
                0u32,
                w,
                h,
                cfg.style.width.to_bits(),
                cfg.style.outline_depth.image_relative_step.to_bits(),
            ])
            .to_vec();
            g.pass_in(
                PassPhase::Overlay,
                "Image-space outlines",
                Op::Compute {
                    program: Dispatch {
                        shader: Shader::Compute(spirv!("outline_image.comp")),
                        bindings: vec![
                            (display.ids, Access::ComputeSample),
                            (display.depth, Access::ComputeSample),
                            (display.color, Access::ComputeReadWrite),
                        ],
                        push,
                    },
                    groups: [w.div_ceil(8), h.div_ceil(8), 1],
                },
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
