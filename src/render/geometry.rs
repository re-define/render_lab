pub mod clusters;
pub(crate) mod draw_list;
pub mod interface;
use super::*;
use crate::rdg::PassPhase;
use std::sync::{Mutex, Weak};

mod skin;
mod skinned_lod;
pub(super) use skin::SkinBatches;
pub use skinned_lod::SkinnedLodSettings;
pub(super) use skinned_lod::SkinnedLods;

#[derive(Default)]
pub(crate) struct MeshCache(Mutex<BTreeMap<(MeshId, u8), MeshSource>>);

struct MeshSource {
    mesh: Weak<Mesh>,
    vertices: Arc<[u8]>,
    faces: Arc<[u8]>,
    influences: Arc<[u8]>,
    last_joint: Option<u16>,
}

#[derive(Clone, Copy)]
pub(crate) struct MeshInputs {
    vertices: Resource,
    faces: Resource,
    influences: Option<Resource>,
    last_joint: Option<u16>,
}

fn packed_vertex(mesh: &Mesh, vertex: usize, position: Vec3, normal: Vec3) -> [f32; 8] {
    let [u, v] = mesh.uv.get(vertex).copied().unwrap_or_default();
    [
        position.x, position.y, position.z, u, normal.x, normal.y, normal.z, v,
    ]
}

pub(crate) fn rigid_triangles<'a>(
    mesh: &'a Mesh,
    model: Mat4,
    selected: Option<&'a [u32]>,
) -> impl Iterator<Item = [[f32; 8]; 3]> + 'a {
    let normal = Mat3::from_mat4(model).inverse().transpose();
    let vertices: Vec<_> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let n = mesh
                .normals
                .get(i)
                .map(|&n| (normal * Vec3::from(n)).normalize_or_zero())
                .unwrap_or_default();
            packed_vertex(mesh, i, model.transform_point3(p.into()), n)
        })
        .collect();
    let count = selected.map_or(mesh.indices.len() / 3, <[u32]>::len);
    (0..count).map(move |i| {
        let start = 3 * selected.map_or(i, |faces| faces[i] as usize);
        std::array::from_fn(|j| vertices[mesh.indices[start + j] as usize])
    })
}

/// Visibility-buffer geometry ABI used by both resident meshes and streamed detail.
pub(crate) fn visibility_mesh(mesh: &Mesh) -> (Vec<[f32; 8]>, Vec<[u32; 4]>) {
    let vertices: Vec<_> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(index, &position)| {
            packed_vertex(
                mesh,
                index,
                position.into(),
                mesh.normals.get(index).copied().unwrap_or_default().into(),
            )
        })
        .collect();
    let faces: Vec<_> = mesh
        .indices
        .chunks_exact(3)
        .map(|f| [f[0], f[1], f[2], 7])
        .collect();
    (vertices, faces)
}
impl MeshSource {
    fn new(mesh: &Arc<Mesh>) -> Self {
        let (vertices, faces) = visibility_mesh(mesh);
        let mut last_joint = None;
        let influences: Vec<_> = mesh
            .joints
            .iter()
            .zip(&mesh.weights)
            .map(|(joints, weights)| {
                let mut vertex = [0u32; 8];
                for i in 0..4 {
                    vertex[i] = u32::from(joints[i]);
                    vertex[4 + i] = weights[i].to_bits();
                    if weights[i] != 0. {
                        last_joint = last_joint.max(Some(joints[i]));
                    }
                }
                vertex
            })
            .collect();
        Self {
            mesh: Arc::downgrade(mesh),
            vertices: bytemuck::cast_slice(&vertices).into(),
            faces: bytemuck::cast_slice(&faces).into(),
            influences: bytemuck::cast_slice(&influences).into(),
            last_joint,
        }
    }
}

impl MeshCache {
    pub(crate) fn rigid_streams(
        &self,
        id: MeshId,
        mesh: &Arc<Mesh>,
        graph: &mut FrameGraph,
    ) -> (Resource, Resource) {
        let streams = self.import((id, 0), mesh, graph);
        (streams.vertices, streams.faces)
    }

    fn import(&self, id: (MeshId, u8), mesh: &Arc<Mesh>, g: &mut Graph) -> MeshInputs {
        let mut cache = self.0.lock().unwrap();
        let current = Arc::downgrade(mesh);
        if !cache
            .get(&id)
            .is_some_and(|entry| entry.mesh.ptr_eq(&current))
        {
            cache.retain(|_, entry| entry.mesh.strong_count() != 0);
            cache.insert(id, MeshSource::new(mesh));
        }
        let entry = &cache[&id];
        let mut input = |label, data: &Arc<[u8]>| g.resident_input(label, data.clone());
        MeshInputs {
            vertices: input("Resident mesh vertices", &entry.vertices),
            faces: input("Resident mesh faces", &entry.faces),
            influences: (!entry.influences.is_empty())
                .then(|| input("Resident joint indices and weights", &entry.influences)),
            last_joint: entry.last_joint,
        }
    }
}

pub struct PosedSurface<'a> {
    pub(crate) instance: &'a RenderInstance,
    pub(crate) geometry: SurfaceGeometry<'a>,
}

impl<'a> PosedSurface<'a> {
    /// A caller supplying source-mesh topology (such as silhouette quads) needs its exact indices.
    pub(crate) fn keep_source_topology(&mut self) {
        debug_assert!(
            self.geometry.resolved.is_none(),
            "keep_source_topology must be called before reserve_skinned_batches"
        );
        self.geometry.source_topology = true;
    }
    pub(crate) fn draw(
        self,
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &'a Snapshot,
        material: SurfaceInstance,
        draws: &mut OrdinaryDrawList,
    ) -> Result<Option<SurfaceBuffers>> {
        self.geometry.draw(g, t, s, self.instance, material, draws)
    }
}

#[derive(Clone, Copy)]
enum ResolvedSkin {
    Culled,
    Active {
        tier: u8,
        inputs: MeshInputs,
        visible: bool,
        within_ray_range: bool,
        previous_skinned: bool,
    },
}

pub(crate) struct SurfaceGeometry<'a> {
    instance_id: Id,
    mesh_id: MeshId,
    pub(crate) mesh: &'a Arc<Mesh>,
    model: Mat4,
    palette: Option<&'a Arc<[Mat4]>>,
    palette_root: Mat4,
    pub(crate) selected: Option<Vec<u32>>,
    edges: Option<&'a [Edge]>,
    source_topology: bool,
    resolved: Option<ResolvedSkin>,
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceBuffers {
    pub vertices: Resource,
    pub faces: Resource,
    pub count: u32,
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub model: Mat4,
}

impl SurfaceBuffers {
    pub const fn new(vertices: Resource, faces: Resource, count: u32, model: Mat4) -> Self {
        Self {
            vertices,
            faces,
            count,
            vertex_offset: 0,
            vertex_count: 0,
            model,
        }
    }

    pub const fn vertex_address(&self) -> AddressEntry {
        AddressEntry::new(self.vertices, self.vertex_offset as u64 * 32)
    }
}

/// Reuse visibility skinning, or pose the actual occlusion mesh for a shadow-only draw.
pub(super) fn shadow_surface(
    g: &mut FrameGraph,
    s: &Snapshot,
    inst: &RenderInstance,
    id: MeshId,
) -> Result<Option<SurfaceBuffers>> {
    if id == inst.mesh
        && let Some(surface) = g.geometry.skinned_surfaces.get(&inst.id)
    {
        return Ok(Some(*surface));
    }
    let mesh = &s.scene.meshes[&id].mesh;
    let Some(palette) = inst.palette.as_ref().filter(|_| !mesh.joints.is_empty()) else {
        return Ok(None);
    };
    let source = *g
        .geometry
        .meshes
        .entry((id, 0))
        .or_insert_with(|| s.scene.mesh_cache.import((id, 0), mesh, &mut g.graph));
    let geometry = SurfaceGeometry {
        instance_id: inst.id,
        mesh_id: id,
        mesh,
        model: inst.model,
        palette: Some(palette),
        palette_root: inst.palette_root,
        selected: None,
        edges: None,
        source_topology: true,
        resolved: None,
    };
    let (vertices, model) = geometry.current(g, source)?;
    Ok(Some(SurfaceBuffers {
        vertices: vertices.buffer,
        faces: source.faces,
        vertex_offset: vertices.vertex_offset,
        vertex_count: vertices.vertex_count,
        count: (mesh.indices.len() / 3).try_into()?,
        model,
    }))
}

impl VisibilityRenderer {
    pub(crate) fn posed_surfaces<'a>(
        &self,
        s: &'a Snapshot,
        include: impl Fn(&RenderInstance) -> bool + Sync,
    ) -> Result<Vec<PosedSurface<'a>>> {
        // Collect instances in slot order so equal-depth primitives keep their draw order.
        let instances: Vec<_> = s
            .scene
            .instances
            .iter()
            .filter(|instance| include(instance))
            .collect();
        self.prepare_surfaces(s, instances)
    }
    pub(crate) fn prepare_surfaces<'a>(
        &self,
        s: &'a Snapshot,
        instances: Vec<&'a Arc<RenderInstance>>,
    ) -> Result<Vec<PosedSurface<'a>>> {
        instances
            .par_iter()
            .map(|&instance| {
                let asset = &s.scene.meshes[&instance.mesh];
                let mesh = &asset.mesh;
                let model = instance.model;
                let mut selected = self.selection.selected_triangles(asset, model, s)?;
                if let Some(chosen) = &selected {
                    let count: u32 = (mesh.indices.len() / 3).try_into()?;
                    ensure!(
                        chosen.iter().all(|&tri| tri < count),
                        "invalid selected triangle"
                    );
                    if chosen.iter().copied().eq(0..count) {
                        selected = None;
                    }
                }
                Ok(PosedSurface {
                    instance,
                    geometry: SurfaceGeometry {
                        instance_id: instance.id,
                        mesh_id: instance.mesh,
                        mesh,
                        model,
                        selected,
                        palette: instance.palette.as_ref(),
                        palette_root: instance.palette_root,
                        source_topology: asset.surface_vertices.is_some()
                            || matches!(
                                instance.appearance.style,
                                Some(crate::scene::InkStyle::Quad | crate::scene::InkStyle::Edges)
                            )
                            || (instance.edge_ink() && asset.topology.is_some()),
                        edges: if instance.edge_ink() {
                            if instance.appearance.style == Some(crate::scene::InkStyle::Edges) {
                                Some(asset.outline_topology())
                            } else {
                                asset.topology.as_ref().map(|v| v.as_slice())
                            }
                        } else {
                            None
                        },
                        resolved: None,
                    },
                })
            })
            .collect()
    }

    pub(crate) fn draw_subset(
        &self,
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &Snapshot,
        include: impl Fn(&RenderInstance) -> bool + Sync,
    ) -> Result<()> {
        g.geometry.instance_visits += s.scene.instances.len();
        draw_surfaces(g, t, s, self.posed_surfaces(s, include)?)
    }
}

impl<'a> SurfaceGeometry<'a> {
    fn count(&self) -> usize {
        self.selected
            .as_ref()
            .map_or(self.mesh.indices.len() / 3, Vec::len)
    }

    fn selected(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.count()).map(|i| {
            self.selected
                .as_ref()
                .map_or(i as u32, |selected| selected[i])
        })
    }

    fn indices(&self, face: u32) -> [u32; 3] {
        let start = face as usize * 3;
        self.mesh.indices[start..start + 3].try_into().unwrap()
    }

    /// GPU vertex slice and model transform for ray-tracing BLAS builds and triangle shadow casters.
    /// The visibility renderer consumes the meshlet streams from draw().
    fn current(&self, g: &mut FrameGraph, inputs: MeshInputs) -> Result<(skin::SkinSlice, Mat4)> {
        let vertex_count: u32 = self.mesh.positions.len().try_into()?;
        Ok(if let Some(palette) = self.palette {
            ensure!(
                inputs
                    .last_joint
                    .is_none_or(|joint| usize::from(joint) < palette.len()),
                "joint index out of range"
            );
            (
                self.skin(g, inputs, [self.model, self.palette_root], palette, false)?,
                Mat4::IDENTITY,
            )
        } else {
            (
                skin::SkinSlice {
                    buffer: inputs.vertices,
                    vertex_offset: 0,
                    vertex_count,
                },
                self.model,
            )
        })
    }

    fn resolve_skin(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        instance: &RenderInstance,
    ) -> Result<ResolvedSkin> {
        let asset = &s.scene.meshes[&self.mesh_id];
        let lods = (self.palette.is_some()
            && self.selected.is_none()
            && !g.geometry.gpu_poses.contains_key(&instance.id))
        .then(|| {
            asset
                .skinned_lods
                .get_or_init(|| SkinnedLods::new(&asset.mesh))
                .as_ref()
        })
        .flatten();
        let settings = SkinnedLodSettings::get(&s.scene);
        let view = lods.map_or(skinned_lod::View::FULL, |l| {
            l.view(
                instance,
                s.camera.view_projection(s.output_extent()),
                s.extent,
                settings,
            )
        });
        let eye = s.camera.eye();
        if let Some(horizon) = instance.regional_hlod {
            let template = asset.ordinary_draw_template(
                s.scene.products_for(instance).and_then(|a| a.local_bounds),
            );
            let eye_local = instance.model.inverse().transform_point3(eye);
            let dx = (template.min.x - eye_local.x)
                .max(eye_local.x - template.max.x)
                .max(0.0);
            let dz = (template.min.z - eye_local.z)
                .max(eye_local.z - template.max.z)
                .max(0.0);
            if dx * dx + dz * dz > horizon * horizon {
                return Ok(ResolvedSkin::Culled);
            }
        }
        let nearest = view
            .world_bounds
            .map_or(self.palette_root.w_axis.truncate(), |(lo, hi)| {
                eye.clamp(lo, hi)
            });
        let within_ray_range = self.palette.is_none()
            || accel::view(s).is_some()
            || (g.accel.request_ray_proxies
                && nearest.distance_squared(eye) <= settings.ray_distance * settings.ray_distance);
        if !view.visible
            && !within_ray_range
            && let Some((lo, hi)) = view.world_bounds
            && let Some(shadows) = &g.geometry.skinned_shadow_views
            && shadows
                .iter()
                .all(|v| !v.intersects_caster(s.camera.eye(), lo, hi))
        {
            g.geometry.culled_skinned.insert(instance.id);
            return Ok(ResolvedSkin::Culled);
        }
        let mut tier = 0;
        let mut mesh = self.mesh;
        if let Some(lods) = lods
            && !self.source_topology
        {
            (tier, mesh) = lods.mesh(&asset.mesh, view.level);
        }
        let inputs = *g
            .geometry
            .meshes
            .entry((self.mesh_id, tier))
            .or_insert_with(|| {
                s.scene
                    .mesh_cache
                    .import((self.mesh_id, tier), mesh, &mut g.graph)
            });
        let previous_skinned = if self.palette.is_some()
            && view.visible
            && g.geometry
                .gpu_poses
                .get(&instance.id)
                .is_none_or(|poses| poses[1].is_some())
            && let Some(history) = s.surface_history(instance)?
            && let Some(prior) = history.previous
        {
            let palette = prior.palette.as_ref().unwrap();
            let compatible = lods.is_none_or(|lods| {
                let frame = s.temporal.as_ref().unwrap();
                let previous_view = lods.view(
                    prior,
                    frame.previous_camera.view_projection(frame.output_extent),
                    s.extent,
                    frame
                        .previous_scene
                        .as_deref()
                        .map(SkinnedLodSettings::get)
                        .unwrap_or_default(),
                );
                previous_view.visible
                    && (self.source_topology
                        || lods.mesh(&asset.mesh, previous_view.level).0 == tier)
            });
            compatible
                && inputs
                    .last_joint
                    .is_none_or(|joint| usize::from(joint) < palette.len())
        } else {
            false
        };
        Ok(ResolvedSkin::Active {
            tier,
            inputs,
            visible: view.visible,
            within_ray_range,
            previous_skinned,
        })
    }

    fn draw(
        mut self,
        g: &mut FrameGraph,
        t: &mut DrawContext,
        s: &'a Snapshot,
        instance: &RenderInstance,
        mut material: SurfaceInstance,
        draws: &mut OrdinaryDrawList,
    ) -> Result<Option<SurfaceBuffers>> {
        let asset = &s.scene.meshes[&self.mesh_id];
        let eye = s.camera.eye();
        let resolved = match self.resolved.take() {
            Some(r) => r,
            None => self.resolve_skin(g, s, instance)?,
        };
        let ResolvedSkin::Active {
            tier,
            inputs,
            visible,
            within_ray_range,
            previous_skinned,
        } = resolved
        else {
            return Ok(None);
        };
        if tier != 0 {
            self.mesh = asset
                .skinned_lods
                .get()
                .and_then(|l| l.as_ref())
                .map_or(self.mesh, |l| l.mesh(&asset.mesh, tier).1);
        }
        let count = self.count().try_into()?;
        let (vertices, model) = self.current(g, inputs)?;
        let faces = if let Some(edges) = self.edges {
            self.outline_masks(g, s, vertices, model, edges)?
        } else if self.selected.is_some() {
            let selected: Vec<_> = self
                .selected()
                .map(|id| {
                    let [a, b, c] = self.indices(id);
                    [a, b, c, 7]
                })
                .collect();
            g.input(
                "Selected mesh faces",
                bytemuck::cast_slice(&selected).to_vec(),
            )
        } else {
            inputs.faces
        };
        let motion = if let Some(history) = s.surface_history(instance)? {
            let source = match (history.previous, self.palette) {
                (Some(prior), Some(_)) if previous_skinned => {
                    let palette = prior.palette.as_ref().unwrap();
                    MotionSource::Skinned(
                        self.skin(g, inputs, [prior.model, prior.palette_root], palette, true)?
                            .address(16),
                    )
                }
                (_, Some(_)) => MotionSource::Unavailable,
                (Some(prior), None) => MotionSource::rigid(self.model, prior.model),
                (None, None) => history
                    .previous_model
                    .map_or(MotionSource::Unavailable, |prev| {
                        MotionSource::rigid(self.model, prev)
                    }),
            };
            Some((history, source))
        } else {
            None
        };
        material.model = model.to_cols_array();
        let item = t.records.register_scene(
            g,
            &mut t.materials,
            s,
            instance,
            material,
            Geometry {
                vertices: vertices.address(32),
                indices: faces,
                clusters: None,
                pages: None,
            },
            motion,
        )?;
        let surface = SurfaceBuffers {
            vertices: vertices.buffer,
            faces,
            count,
            vertex_offset: vertices.vertex_offset,
            vertex_count: vertices.vertex_count,
            model,
        };
        if self.palette.is_some() && self.selected.is_none() {
            g.geometry.skinned_surfaces.insert(
                instance.id,
                SurfaceBuffers {
                    faces: inputs.faces,
                    ..surface
                },
            );
        }
        let source_material = instance.material.map(|id| &s.scene.materials[&id]);
        if !instance.emitter && within_ray_range && source_material.is_none_or(|m| m.solid_caster())
        {
            let mut ray = accel::Surface::new(
                SurfaceBuffers {
                    faces: if self.selected.is_none() {
                        inputs.faces
                    } else {
                        faces
                    },
                    ..surface
                },
                material.color,
                material.params[0],
                self.palette.is_some(),
                instance
                    .material
                    .map_or(0, |m| s.scene.routes.material_slots[&m] as u32),
            );
            ray.surface_attributes = asset.surface_buffer(g);
            ray.tint = instance.appearance.tint;
            if self.palette.is_some() {
                ray.owner = Some(
                    instance.id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ self.mesh_id.0
                        ^ u64::from(tier).rotate_left(53),
                );
            }
            if let Some(proxy) = s
                .scene
                .products_for(instance)
                .and_then(|a| a.occlusion_override())
            {
                let id = MeshId(proxy);
                let mesh = &s.scene.meshes[&id].mesh;
                let source = *g
                    .geometry
                    .meshes
                    .entry((id, 0))
                    .or_insert_with(|| s.scene.mesh_cache.import((id, 0), mesh, &mut g.graph));
                ray.shadow_proxy = Some(SurfaceBuffers::new(
                    source.vertices,
                    source.faces,
                    (mesh.indices.len() / 3).try_into()?,
                    instance.model,
                ));
            }
            g.publish_ray_surface(ray);
        }
        // Offscreen casters still supply the current pose to VSM, reflections and shadows.
        if !visible {
            return Ok(None);
        }
        if instance.appearance.ink != crate::scene::Ink::Off
            && let Some(mode @ (crate::scene::InkStyle::Hull | crate::scene::InkStyle::Quad)) =
                instance.appearance.style
        {
            t.outlines.push((instance.mesh, surface, mode));
        }
        if let Some(source) = source_material.filter(|m| m.alpha_mode != AlphaMode::Opaque) {
            ensure!(
                !matches!(
                    (&source.alpha_mode, &source.shading),
                    (AlphaMode::Blend, crate::scene::Shading::Custom(_))
                ),
                "custom material {:?} has no transparent pass on entity {}",
                source.shading,
                instance.id
            );
            // A negative-scale glTF node reverses the front-face winding.
            let facing = u32::from(source.gi_hit.two_sided)
                | (u32::from(instance.model.determinant() < 0.) << 1);
            let draw = transparency::BlendSurface {
                item,
                triangles: count,
                facing,
            };
            match source.alpha_mode {
                AlphaMode::Opaque => {}
                AlphaMode::Mask { cutoff } => {
                    transparency::mask(g, t, s, surface, draw, material, cutoff);
                    return Ok(Some(surface));
                }
                AlphaMode::Blend => {
                    if count != 0 {
                        t.blended.push(draw);
                    }
                    return Ok(Some(surface));
                }
            }
        }
        if instance.regional_hlod.is_some() {
            let template = asset.ordinary_draw_template(
                s.scene.products_for(instance).and_then(|a| a.local_bounds),
            );
            if !template.intersects_view(s.view_projection() * instance.model) {
                return Ok(Some(surface));
            }
            let eye_local = instance.model.inverse().transform_point3(eye);
            let origin = instance.model.w_axis.truncate() / crate::scene::regions::CELL;
            let aligned = instance.model
                == Mat4::from_translation(instance.model.w_axis.truncate())
                && origin.x == origin.x.round()
                && origin.z == origin.z.round();
            let holes = s.region_holes.as_deref().unwrap_or_default();
            let radius = s
                .region_visual_radius
                .filter(|_| aligned && s.region_holes.is_some())
                .unwrap_or(-1.);
            let mut params = vec![
                eye_local.x.to_bits(),
                eye_local.z.to_bits(),
                radius.to_bits(),
            ];
            let (shader, holes) = if radius >= 0. && !holes.is_empty() {
                let buffer = if let Some(resource) = g.geometry.district_holes {
                    resource
                } else {
                    let resource = g.input(
                        "Incomplete regional cells",
                        bytemuck::cast_slice(holes).to_vec(),
                    );
                    g.geometry.district_holes = Some(resource);
                    resource
                };
                params.extend([
                    origin.x as i32 as u32,
                    origin.z as i32 as u32,
                    u32::try_from(holes.len())?,
                ]);
                (spirv!("district_partial.mesh").as_slice(), Some(buffer))
            } else {
                (spirv!("district.mesh").as_slice(), None)
            };
            let anchor = [
                s.region_origin[0].wrapping_add(origin.x as i64),
                s.region_origin[1].wrapping_add(origin.z as i64),
            ];
            params.extend([
                s.hlod_handoff().to_bits(),
                crate::scene::regions::cell_pattern(anchor),
            ]);
            super::raster_surface(
                g,
                &mut t.targets,
                s,
                &surface,
                item,
                (
                    Shader::Mesh(shader, spirv!("visibility_plant.frag")),
                    bytemuck::cast_slice(&params),
                    holes,
                ),
            );
            return Ok(Some(surface));
        }
        draws.push(
            surface,
            item,
            &s.scene.meshes[&self.mesh_id].ordinary_draw_template(
                s.scene.products_for(instance).and_then(|a| a.local_bounds),
            ),
            self.palette.is_some(),
        );
        Ok(Some(surface))
    }

    fn skin(
        &self,
        g: &mut FrameGraph,
        input: MeshInputs,
        transforms: [Mat4; 2],
        palette: &Arc<[Mat4]>,
        previous: bool,
    ) -> Result<skin::SkinSlice> {
        let count = self.mesh.positions.len().try_into()?;
        if let Some(pose) = g
            .geometry
            .gpu_poses
            .get(&self.instance_id)
            .and_then(|poses| poses[usize::from(previous)])
        {
            return g.geometry.skins.add_gpu(
                &mut g.graph,
                input,
                count,
                transforms,
                pose,
                previous,
            );
        }
        g.geometry
            .skins
            .add(&mut g.graph, input, count, transforms, palette, previous)
    }

    fn outline_masks(
        &self,
        g: &mut FrameGraph,
        s: &Snapshot,
        vertices: skin::SkinSlice,
        model: Mat4,
        edges: &[Edge],
    ) -> Result<Resource> {
        type OutlineRecordCache = std::collections::HashMap<(usize, usize, u64), Arc<[u8]>>;
        static OUTLINE_RECORD_CACHE: std::sync::LazyLock<std::sync::Mutex<OutlineRecordCache>> =
            std::sync::LazyLock::new(Default::default);
        let count: u32 = self.count().try_into()?;
        let mut sel_hash = std::hash::DefaultHasher::new();
        if let Some(sel) = &self.selected {
            std::hash::Hash::hash(sel, &mut sel_hash);
        }
        let cache_key = (
            self.mesh.indices.as_ptr() as usize,
            edges.as_ptr() as usize,
            std::hash::Hasher::finish(&sel_hash),
        );
        let cached_bytes = {
            let cache = OUTLINE_RECORD_CACHE
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.get(&cache_key).cloned()
        };
        let record_bytes = match cached_bytes {
            Some(bytes) => bytes,
            None => {
                let mut tests = BTreeMap::<u32, Vec<[u32; 4]>>::new();
                let mut boundary = BTreeMap::<u32, u32>::new();
                for edge in edges {
                    for &id in &edge.faces {
                        let tri = self.indices(id);
                        if let Some(corner) = tri.iter().position(|i| !edge.vertices.contains(i)) {
                            let bit = 1u32 << corner;
                            if let [a, b] = edge.faces.as_slice() {
                                let [x, y, z] = self.indices(if id == *a { *b } else { *a });
                                tests.entry(id).or_default().push([x, y, z, bit]);
                            } else {
                                *boundary.entry(id).or_default() |= bit;
                            }
                        }
                    }
                }
                let mut records = vec![[0u32; 4]; count as usize * 2];
                for (i, id) in self.selected().enumerate() {
                    let [a, b, c] = self.indices(id);
                    records[2 * i] = [a, b, c, boundary.get(&id).copied().unwrap_or_default()];
                    if let Some(neighbors) = tests.get(&id) {
                        records[2 * i + 1] =
                            [records.len().try_into()?, neighbors.len().try_into()?, 0, 0];
                        records.extend_from_slice(neighbors);
                    }
                }
                let bytes: Arc<[u8]> = bytemuck::cast_slice(&records).into();
                let mut cache = OUTLINE_RECORD_CACHE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if cache.len() >= 256 {
                    cache.clear();
                }
                cache.insert(cache_key, bytes.clone());
                bytes
            }
        };
        let records = g.resident_input("Outline neighbor triangles", record_bytes);
        let mut params = model.to_cols_array().to_vec();
        params.extend(s.camera.eye().extend(1.).to_array());
        let view = g.input(
            "Outline model and eye",
            bytemuck::cast_slice(&params).to_vec(),
        );
        let output = g.resource(
            "Faces with GPU outline masks",
            Storage::Buffer {
                bytes: (count as usize * 16).max(16),
                initial: None,
            },
        );
        let groups = count.div_ceil(64);
        g.pass_in(
            PassPhase::Overlay,
            "Classify mesh outline edges",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(include_bytes!(concat!(
                        env!("OUT_DIR"),
                        "/outline_edges.comp.spv"
                    ))),
                    bindings: vec![
                        (vertices.buffer, Access::ComputeRead),
                        (records, Access::ComputeRead),
                        (view, Access::ComputeRead),
                        (output, Access::ComputeWrite),
                    ],
                    push: bytemuck::bytes_of(&[count, vertices.vertex_offset]).to_vec(),
                },
                groups: [groups.min(32768), groups.div_ceil(32768), 1],
            },
        );
        Ok(output)
    }
}

#[cfg(test)]
mod district_tests {
    use super::*;
    #[test]
    #[ignore = "requires Vulkan mesh shaders and VK_EXT_descriptor_heap"]
    fn gpu_district_keeps_only_the_missing_cell_before_and_after_rebase() -> Result<()> {
        use crate::scene::regions::{CELL, REGIONAL_HLOD, pack_hlod_cell};
        let mut world = World::demo();
        let mut instances = world
            .entities
            .iter()
            .filter_map(|(&id, e)| e.instance.as_ref().map(|i| (id, i.mesh)))
            .collect::<Vec<_>>();
        let (district, mesh) = instances.remove(0);
        for (id, _) in instances {
            world.entities.get_mut(&id).unwrap().instance = None;
        }
        let geometry = Arc::make_mut(
            world
                .entities
                .get_mut(&mesh)
                .unwrap()
                .mesh
                .as_mut()
                .unwrap(),
        );
        geometry.uv = vec![[0., pack_hlod_cell(0, 0)]; geometry.positions.len()];
        let row = world.entities.get_mut(&district).unwrap();
        row.components.insert(REGIONAL_HLOD.into(), 1000.0.into());
        row.components
            .insert(crate::scene::regions::HLOD_HANDOFF.into(), 4.0.into());
        row.instance.as_mut().unwrap().outline = false;
        let mut gpu = crate::rhi::Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let renderer = Forward::default();
        for anchor in [[-1, 2], [0, 0]] {
            let p = Vec3::new(anchor[0] as f32 * CELL, 0., anchor[1] as f32 * CELL);
            world.set_local(district, Mat4::from_translation(p))?;
            let camera = Camera {
                target: p,
                yaw: -0.8,
                distance: 16.,
                ..Camera::default()
            };
            let mut snap = Snapshot::new(&world, camera, [96, 96], Default::default())?;

            let mut draw = |holes: Option<Arc<[[i32; 2]]>>, radius| -> Result<Vec<u8>> {
                snap.region_visual_radius = Some(radius);
                snap.region_holes = holes;
                Ok(gpu
                    .execute(renderer.build(&snap)?.compile()?, &pool)?
                    .pixels)
            };
            let full = draw(None, 128.)?;
            let covered = draw(Some(Arc::from([])), 128.)?;
            let eye = camera.eye() - p;
            let xz = glam::Vec2::new(eye.x, eye.z);
            let distance = xz.distance(xz.clamp(glam::Vec2::ZERO, glam::Vec2::splat(CELL)));
            let half = draw(Some(Arc::from([])), distance + 2.)?;
            assert_ne!(half, covered);
            assert_ne!(half, full);
            assert_eq!(draw(Some(Arc::from([anchor])), distance + 2.)?, full);
            assert_ne!(full, covered);
            assert_eq!(draw(Some(Arc::from([anchor])), 128.)?, full);
            assert_eq!(
                draw(Some(Arc::from([[anchor[0] - 1, anchor[1] + 1]])), 128.)?,
                covered
            );
        }
        Ok(())
    }
}

pub(super) fn vertex_matrix(
    mesh: &Mesh,
    k: usize,
    model: Mat4,
    palette: Option<&[Mat4]>,
) -> Result<Mat4> {
    if let Some(p) = palette
        && let Some(weights) = mesh.weights.get(k)
    {
        let mut sum = 0.;
        let mut m = Mat4::ZERO;
        for (&j, &v) in mesh.joints[k].iter().zip(weights) {
            if v != 0. {
                ensure!((j as usize) < p.len(), "joint index out of range");
                m += p[j as usize] * v;
                sum += v;
            }
        }
        if sum > 0. {
            return Ok(m * (1. / sum));
        }
    }
    Ok(model)
}
/// Returns triangle IDs in the mesh's index stream. Plugins can select a cluster cut per instance.
pub trait GeometrySelection: Send + Sync {
    /// A contiguous full-mesh selection uses the shared index buffer.
    fn triangles(&self, mesh: &MeshAsset, model: Mat4, view: &Snapshot) -> Result<Vec<u32>>;

    fn selected_triangles(
        &self,
        mesh: &MeshAsset,
        model: Mat4,
        view: &Snapshot,
    ) -> Result<Option<Vec<u32>>> {
        self.triangles(mesh, model, view).map(Some)
    }
}
pub struct AllTriangles;
impl GeometrySelection for AllTriangles {
    fn triangles(&self, e: &MeshAsset, _: Mat4, _: &Snapshot) -> Result<Vec<u32>> {
        if let Some(clusters) = &e.meshlets {
            return Ok(clusters
                .iter()
                .filter(|c| c.refined_group.is_none())
                .flat_map(|c| c.triangles.iter().copied())
                .collect());
        }
        Ok((0..(e.mesh.indices.len() / 3).try_into()?).collect())
    }

    fn selected_triangles(
        &self,
        mesh: &MeshAsset,
        model: Mat4,
        view: &Snapshot,
    ) -> Result<Option<Vec<u32>>> {
        if mesh.meshlets.is_some() {
            self.triangles(mesh, model, view).map(Some)
        } else {
            Ok(None)
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    pub vertices: AddressEntry,
    pub indices: Resource,
    pub clusters: Option<Resource>,
    pub pages: Option<Resource>,
}

#[derive(Default)]
pub(crate) struct GeometryFrame {
    pub(crate) district_holes: Option<Resource>,
    pub(crate) counted_region_surfaces:
        Option<crate::render::geometry::clusters::count_visible::CountedSurfaces>,
    pub(crate) region_model_rows: usize,
    pub(crate) instance_visits: usize,

    pub(in crate::render) meshes: BTreeMap<(MeshId, u8), MeshInputs>,
    pub(in crate::render) skins: SkinBatches,
    pub(crate) gpu_poses: BTreeMap<Id, [Option<Resource>; 2]>,
    /// Already-posed GPU-skinned `SurfaceBuffers` keyed by `RenderInstance::id` for GPU VSM shadow casters.
    pub(crate) skinned_surfaces: std::collections::BTreeMap<crate::scene::Id, SurfaceBuffers>,
    /// None preserves current poses for callers that have not declared shadow coverage.
    pub(crate) skinned_shadow_views: Option<Vec<CasterCoverage>>,
    pub(crate) culled_skinned: std::collections::BTreeSet<crate::scene::Id>,
}

/// Pre-resolve skinned surfaces and reserve one contiguous vertex span per skinning batch
/// before drawing in slot order so RDG tracks one range per batch instead of one per instance.
pub(crate) fn reserve_skinned_batches(
    g: &mut FrameGraph,
    s: &Snapshot,
    surfaces: &mut [PosedSurface<'_>],
) -> Result<()> {
    let mut resv = skin::SkinReservation::default();
    for surface in surfaces.iter_mut() {
        let Some(palette) = surface.geometry.palette else {
            continue;
        };
        let resolved = surface.geometry.resolve_skin(g, s, surface.instance)?;
        if let ResolvedSkin::Active {
            tier,
            inputs,
            previous_skinned,
            ..
        } = resolved
        {
            let asset = &s.scene.meshes[&surface.geometry.mesh_id];
            let mesh = if tier != 0 {
                asset
                    .skinned_lods
                    .get()
                    .and_then(|l| l.as_ref())
                    .map_or(surface.geometry.mesh, |l| l.mesh(&asset.mesh, tier).1)
            } else {
                surface.geometry.mesh
            };
            let count: u32 = mesh.positions.len().try_into()?;
            if let Some(pose) = g
                .geometry
                .gpu_poses
                .get(&surface.geometry.instance_id)
                .and_then(|poses| poses[0])
            {
                g.geometry
                    .skins
                    .plan_gpu(&mut resv, inputs, count, pose, false)?;
            } else {
                g.geometry
                    .skins
                    .plan_cpu(&mut resv, inputs, count, palette, false)?;
            }
            if previous_skinned {
                if let Some(pose) = g
                    .geometry
                    .gpu_poses
                    .get(&surface.geometry.instance_id)
                    .and_then(|poses| poses[1])
                {
                    g.geometry
                        .skins
                        .plan_gpu(&mut resv, inputs, count, pose, true)?;
                } else if let Some(prior) = s
                    .surface_history(surface.instance)?
                    .and_then(|h| h.previous)
                {
                    let prev_palette = prior.palette.as_ref().unwrap();
                    g.geometry
                        .skins
                        .plan_cpu(&mut resv, inputs, count, prev_palette, true)?;
                }
            }
        }
        surface.geometry.resolved = Some(resolved);
    }
    g.geometry.skins.commit_reservation(&mut g.graph, resv)
}

pub(crate) fn draw_surfaces(
    g: &mut FrameGraph,
    t: &mut crate::render::DrawContext,
    s: &Snapshot,
    mut surfaces: Vec<PosedSurface<'_>>,
) -> Result<()> {
    reserve_skinned_batches(g, s, &mut surfaces)?;
    let mut draws = crate::render::OrdinaryDrawList::default();
    for surface in surfaces {
        let item = t.materials.material(s, surface.instance, Mat4::IDENTITY)?;
        surface.draw(g, t, s, item, &mut draws)?;
    }
    draws.emit(g, &mut t.targets, s)
}

/// A camera-relative region in which offscreen geometry can still cast a visible shadow.
#[derive(Clone, Copy)]
pub struct CasterCoverage {
    pub(crate) basis: Mat4,
    pub(crate) half_width: f32,
}
impl CasterCoverage {
    pub(crate) fn intersects_caster(self, eye: Vec3, lo: Vec3, hi: Vec3) -> bool {
        let basis = self.basis;
        let center = basis.transform_point3((hi + lo) * 0.5 - eye).truncate();
        let half = (hi - lo) * 0.5;
        let radius = (basis.x_axis.abs() * half.x
            + basis.y_axis.abs() * half.y
            + basis.z_axis.abs() * half.z)
            .truncate()
            .truncate();
        (center.abs() - radius).max_element() <= self.half_width
    }
}

pub(in crate::render) fn prewarm(shaders: &mut Vec<crate::rdg::Shader>) {
    use crate::{rdg::Shader, render::spirv};
    shaders.extend([
        Shader::Compute(spirv!("skin.comp")),
        Shader::Compute(spirv!("skin_previous.comp")),
        Shader::Compute(spirv!("outline_edges.comp")),
        Shader::Compute(spirv!("ordinary_cull.comp")),
        Shader::Compute(spirv!("ordinary_work.comp")),
        Shader::Mesh(spirv!("ordinary.mesh"), spirv!("visibility.frag")),
        Shader::Compute(spirv!("count_region_visibility.comp")),
        Shader::Mesh(spirv!("district.mesh"), spirv!("visibility_plant.frag")),
        Shader::Mesh(
            spirv!("district_partial.mesh"),
            spirv!("visibility_plant.frag"),
        ),
    ]);
}
