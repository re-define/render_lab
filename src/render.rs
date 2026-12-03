use crate::{rdg::*, scene::*};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use rayon::prelude::*;
use std::{collections::BTreeMap, sync::Arc};
pub(crate) use visibility::{FrameLighting, MaterialInputs, ResolveInputs};
mod frame_graph;
pub use frame_graph::{FrameGraph, FramePlan, FrameProducts};
pub(crate) use frame_graph::{FrameStamp, RayShadowHints};
mod atlas;
pub(crate) use atlas::{Atlas, AtlasCache};
pub mod clusters;
pub(crate) mod composition;
mod draw_list;
mod geometry;
pub mod ibl;
pub(crate) mod lighting;
pub(crate) use draw_list::{MeshTemplate, OrdinaryDrawList};
mod lights;
mod motion;
pub(crate) mod rays;
pub(crate) use geometry::{MeshCache, PosedSurface, rigid_triangles, visibility_mesh};
pub use geometry::{SkinnedLodSettings, SurfaceBuffers};
pub use lights::RenderLight;
pub(crate) use lights::{GpuLight, pack_lights};
pub(crate) use motion::MotionSource;
pub use rays::Surface as RaySurface;
mod scene;
pub use scene::{
    ExtractionStats, GeometryPath, MaterialId, MeshAsset, MeshId, RenderInstance, RenderScene,
    SceneExtractor,
};
pub use scene::{SnapshotComponent, SnapshotContext, SnapshotValue};

/// Optional authored route shared by viewport playback and deterministic captures.
#[derive(Clone, Copy)]
pub struct CameraRoute {
    pub seconds: f32,
    pub sample: fn(f32) -> Camera,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    /// Minimum near distance in scene units, capped at half the orbit arm for close inspection.
    pub near_floor: f32,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 5.5,
            yaw: 0.35,
            pitch: 0.2,
            near_floor: 0.,
        }
    }
}
impl Camera {
    pub fn eye(self) -> Vec3 {
        self.target
            + self.distance
                * Vec3::new(
                    self.yaw.sin() * self.pitch.cos(),
                    self.pitch.sin(),
                    self.yaw.cos() * self.pitch.cos(),
                )
    }
    pub fn forward(self) -> Vec3 {
        (self.target - self.eye()).normalize_or_zero()
    }
    pub fn right(self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or_zero()
    }
    pub fn translate(&mut self, side: f32, forward: f32, dt: f32) {
        let direction = self.forward();
        let right = direction.cross(Vec3::Y).normalize_or_zero();
        let delta = (direction * forward + right * side).clamp_length_max(1.);
        self.target += delta * (self.distance * 0.6).max(0.1) * dt;
    }
    pub fn move_local(&mut self, side: f32, vertical: f32, forward: f32, speed: f32, dt: f32) {
        let delta = (self.right() * side + Vec3::Y * vertical + self.forward() * forward)
            .clamp_length_max(1.);
        self.target += delta * speed.max(0.) * dt;
    }
    pub fn look(&mut self, dx: f32, dy: f32) {
        let eye = self.eye();
        self.yaw -= dx;
        self.pitch = (self.pitch + dy).clamp(-1.55, 1.55);
        self.target += eye - self.eye();
    }
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx;
        self.pitch = (self.pitch + dy).clamp(-1.55, 1.55);
    }
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let forward = self.forward();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = (self.distance * 0.0015).max(1e-4);
        self.target += (-right * dx + up * dy) * scale;
    }
    pub fn zoom(&mut self, steps: f32) {
        if steps != 0. {
            self.distance = (self.distance * (-steps * 0.12).exp()).clamp(0.05, 50_000.);
        }
    }
    pub fn near_plane(self) -> f32 {
        (self.distance * 0.001)
            .max(self.near_floor.min(self.distance * 0.5))
            .max(0.0001)
    }
    pub fn view_projection(self, [w, h]: [u32; 2]) -> Mat4 {
        let mut p = perspective_reverse_rh(
            50f32.to_radians(),
            w as f32 / h as f32,
            self.near_plane(),
            self.distance * 1000.,
        );
        p.y_axis.y *= -1.;
        p * Mat4::look_at_rh(self.eye(), self.target, Vec3::Y)
    }
    pub fn fit(world: &World) -> Result<Self> {
        let transforms = world.transforms()?;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for (id, e) in &world.entities {
            if let Some(i) = &e.instance {
                let mesh = world.entities[&i.mesh].mesh.as_ref().unwrap();
                let palette = joint_palette(world, e, &transforms);
                for (k, &v) in mesh.positions.iter().enumerate() {
                    let p = vertex_matrix(mesh, k, transforms[id], palette.as_deref())?
                        .transform_point3(v.into());
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
        }
        Ok(if lo.is_finite() {
            Self {
                target: (lo + hi) * 0.5,
                distance: (hi - lo).length().max(0.1) * 1.4,
                ..Default::default()
            }
        } else {
            Self::default()
        })
    }
}

/// Right-handed Reverse-Z perspective matrix mapping `z_near -> 1.0` and `z_far -> 0.0`.
pub fn perspective_reverse_rh(
    fov_y_radians: f32,
    aspect_ratio: f32,
    z_near: f32,
    z_far: f32,
) -> Mat4 {
    let (sin_fov, cos_fov) = (0.5 * fov_y_radians).sin_cos();
    let h = cos_fov / sin_fov;
    let w = h / aspect_ratio;
    let r = z_near / (z_far - z_near);
    Mat4::from_cols(
        glam::Vec4::new(w, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, h, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, r, -1.0),
        glam::Vec4::new(0.0, 0.0, r * z_far, 0.0),
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraMode {
    #[default]
    Orbit,
    FreeFly,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraInput {
    pub drag: [f32; 2],
    pub pan: [f32; 2],
    pub move_axes: [f32; 3],
    pub scroll_steps: f32,
    pub fast: bool,
    pub slow: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraControl {
    pub mode: CameraMode,
    pub speed_override: Option<f32>,
    pub speed_scale: f32,
    pub fast_multiplier: f32,
    pub slow_multiplier: f32,
    pub sensitivity: f32,
}

impl Default for CameraControl {
    fn default() -> Self {
        Self {
            mode: CameraMode::Orbit,
            speed_override: None,
            speed_scale: 1.,
            fast_multiplier: 3.,
            slow_multiplier: 0.25,
            sensitivity: 0.003,
        }
    }
}

impl CameraControl {
    pub fn toggle_mode(&mut self) -> CameraMode {
        self.mode = match self.mode {
            CameraMode::Orbit => CameraMode::FreeFly,
            CameraMode::FreeFly => CameraMode::Orbit,
        };
        self.mode
    }

    pub fn effective_speed(&self, camera: Camera, fast: bool, slow: bool) -> f32 {
        let base = self
            .speed_override
            .unwrap_or_else(|| (camera.distance * 0.6).max(0.1))
            * self.speed_scale;
        let factor = if fast && !slow {
            self.fast_multiplier
        } else if slow && !fast {
            self.slow_multiplier
        } else {
            1.
        };
        base * factor
    }

    pub fn apply(&mut self, camera: &mut Camera, input: CameraInput, dt: f32) -> bool {
        let before = *camera;
        let [dx, dy] = input.drag;
        let [px, py] = input.pan;
        let [side, vertical, forward] = input.move_axes;
        match self.mode {
            CameraMode::Orbit => {
                if dx != 0. || dy != 0. {
                    camera.orbit(dx * self.sensitivity, dy * self.sensitivity);
                }
                if px != 0. || py != 0. {
                    camera.pan(px, py);
                }
                if input.scroll_steps != 0. {
                    camera.zoom(input.scroll_steps);
                }
            }
            CameraMode::FreeFly => {
                if dx != 0. || dy != 0. {
                    camera.look(dx * self.sensitivity, dy * self.sensitivity);
                }
                if px != 0. || py != 0. {
                    camera.pan(px, py);
                }
                if input.scroll_steps != 0. {
                    self.speed_scale =
                        (self.speed_scale * (input.scroll_steps * 0.15).exp()).clamp(0.01, 100.);
                }
            }
        }
        if side != 0. || vertical != 0. || forward != 0. {
            let speed = self.effective_speed(*camera, input.fast, input.slow);
            camera.move_local(side, vertical, forward, speed, dt);
        }
        *camera != before
    }
}
fn joint_palette(w: &World, e: &Entity, transforms: &BTreeMap<Id, Mat4>) -> Option<Vec<Mat4>> {
    e.skin_binding
        .and_then(|s| w.entities[&s].skin.as_ref())
        .map(|skin| {
            skin.joints
                .iter()
                .zip(&skin.inverse_bind)
                .map(|(j, ib)| transforms[j] * *ib)
                .collect::<Vec<_>>()
        })
}
fn vertex_matrix(mesh: &Mesh, k: usize, model: Mat4, palette: Option<&[Mat4]>) -> Result<Mat4> {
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
mod materials;
pub use materials::{LightingInput, MaterialCode, MaterialPrograms};
pub(crate) use materials::{material_code, spirv};
pub mod post;
pub struct Snapshot {
    pub region_origin: [i64; 2],
    pub(crate) stream_limits: crate::streaming::settings::SharedLimits,
    pub(crate) secondary_view: bool,
    pub(crate) stream_adapter: Option<[u8; 8]>,
    pub(crate) region_proxies: crate::scene::regions::ProxySet,
    pub(crate) region_holes: Option<Arc<[[i32; 2]]>>,
    pub(crate) region_visual_radius: Option<f32>,
    /// Capabilities of the backend which will execute this snapshot.
    pub buffer_atomic64: bool,
    /// Keep individual mesh draws for correctness and performance comparisons.
    pub reference_draws: bool,
    pub ray_caps: crate::rhi::RayCapabilities,
    pub materials: Arc<MaterialPrograms>,
    pub scene: Arc<RenderScene>,
    pub camera: Camera,
    pub extent: [u32; 2],
    pub(crate) temporal: Option<post::TemporalFrame>,
    pub(crate) previous_deformation: Option<Arc<RenderScene>>,
}
impl Snapshot {
    pub fn new(
        world: &World,
        camera: Camera,
        extent: [u32; 2],
        materials: Arc<MaterialPrograms>,
    ) -> Result<Self> {
        SceneExtractor::default().snapshot(world, camera, extent, materials)
    }

    /// A second view reads the same extracted scene, with its own camera and temporal sequence.
    pub(crate) fn for_camera(&self, camera: Camera, extent: [u32; 2]) -> Self {
        Self {
            region_origin: self.region_origin,
            secondary_view: true,
            stream_limits: self.stream_limits,
            region_proxies: self.region_proxies.clone(),
            region_holes: self.region_holes.clone(),
            region_visual_radius: self.region_visual_radius,
            stream_adapter: self.stream_adapter,
            camera,
            extent,
            scene: self.scene.clone(),
            materials: self.materials.clone(),
            temporal: None,
            previous_deformation: None,
            ray_caps: self.ray_caps,
            buffer_atomic64: self.buffer_atomic64,
            reference_draws: self.reference_draws,
        }
    }

    pub fn view_projection(&self) -> Mat4 {
        let vp = self.camera.view_projection(self.output_extent());
        if let Some(frame) = &self.temporal {
            Mat4::from_translation(Vec3::new(
                2. * frame.jitter[0] / self.extent[0] as f32,
                2. * frame.jitter[1] / self.extent[1] as f32,
                0.,
            )) * vp
        } else {
            vp
        }
    }

    pub fn output_extent(&self) -> [u32; 2] {
        self.temporal
            .as_ref()
            .map_or(self.extent, |frame| frame.output_extent)
    }
}
pub trait Technique: Send + Sync {
    fn build(&self, snapshot: &Snapshot) -> Result<FrameGraph>;
    /// Variants known at scene load, including passes that appear only after streaming.
    fn prewarm_shaders(&self, _shaders: &mut Vec<crate::rdg::Shader>) {}
    fn residency_views(&self, camera: Camera, sources: &mut Vec<Vec3>) {
        sources.push(camera.eye());
    }
    /// Prepare an optional feature before publishing the scene setting that makes it visible.
    fn prepare_feature(
        &self,
        _feature: &str,
        _world: &crate::scene::World,
        _tasks: &rayon::ThreadPool,
    ) -> Result<()> {
        Ok(())
    }
    /// Version of accumulated final color. A color-only change preserves geometry motion history.
    fn color_revision(&self, _scene: &RenderScene) -> u64 {
        0
    }
    /// Request surface motion even when the post-processing backend is disabled.
    fn needs_surface_motion(&self, _snapshot: &Snapshot) -> bool {
        false
    }
    fn accepts_temporal_inputs(&self, _snapshot: &Snapshot) -> bool {
        true
    }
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
/// Ordinary geometry front end for the visibility renderer.
pub type Forward = VisibilityRenderer;
pub struct VisibilityRenderer {
    pub selection: Arc<dyn GeometrySelection>,
}
impl Default for VisibilityRenderer {
    fn default() -> Self {
        Self {
            selection: Arc::new(AllTriangles),
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct SurfaceInstance {
    pub model: [f32; 16],
    pub color: [f32; 4],
    pub params: [f32; 4],
    pub tex: [u32; 4],
    pub routing: [u32; 4],
    pub metallic_roughness: [u32; 4],
}
impl SurfaceInstance {
    const MATERIAL_OFFSET: usize = std::mem::offset_of!(Self, color);
    /// Bit in tex.w shared with shaders/cluster.glsl.
    pub(crate) const TEMPORAL_REACTIVE: u32 = 1024;
    pub(crate) const LIGHT_EMITTER: u32 = 8192;
}
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct ShadeItem {
    instance: SurfaceInstance,
    refs: [u32; 4],
}
#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    pub vertices: AddressEntry,
    pub indices: Resource,
    pub clusters: Option<Resource>,
    pub pages: Option<Resource>,
}
pub(crate) struct SurfacePrefix {
    pub count: u32,
    pub shade: Resource,
    pub motion: Option<Resource>,
}
pub(crate) struct Targets {
    pub visibility: Resource,
    pub depth: Resource,
    pub clear: bool,
    texture: Resource,
    pub(crate) background: u32,
    atlas: Arc<Atlas>,
    items: Vec<ShadeItem>,
    ordinary: tables::OrdinarySlots,
    shared_materials: Option<crate::rdg::rows::Rows>,
    tables: Option<(Resource, Resource)>,
    pub(crate) full_upload: bool,
    pub(crate) prefix: Option<SurfacePrefix>,
    motion: Option<motion::Table>,
    addresses: Vec<AddressEntry>,
    meshes: BTreeMap<(MeshId, u8), geometry::MeshInputs>,
    blended: Vec<transparency::BlendSurface>,
}
impl Targets {
    pub fn material(
        &self,
        s: &Snapshot,
        i: &RenderInstance,
        model: Mat4,
    ) -> Result<SurfaceInstance> {
        let reactive = s
            .temporal
            .as_ref()
            .is_some_and(|frame| i.is_skinned() || frame.moved(i.id));
        let slot = i
            .material
            .map_or(0, |id| s.scene.routes.material_slots[&id]);
        let mut result = if let Some(rows) = &self.shared_materials {
            let mut result = SurfaceInstance::zeroed();
            bytemuck::bytes_of_mut(&mut result)[SurfaceInstance::MATERIAL_OFFSET..]
                .copy_from_slice(rows.record(slot));
            result
        } else {
            let fallback = Material::default();
            let m = i
                .material
                .and_then(|id| s.scene.materials.get(&id))
                .map(Arc::as_ref)
                .unwrap_or(&fallback);
            self.material_value(s, m, slot)?
        };
        result.model = model.to_cols_array();
        result.tex[3] = i.surface_flags()
            | if reactive {
                SurfaceInstance::TEMPORAL_REACTIVE
            } else {
                0
            };
        Ok(result)
    }
    pub(crate) fn material_value(
        &self,
        s: &Snapshot,
        m: &Material,
        slot: usize,
    ) -> Result<SurfaceInstance> {
        let tex = m.texture.map_or([0, 1, 1], |k| self.atlas.locations[&k]);
        Ok(SurfaceInstance {
            model: Mat4::IDENTITY.to_cols_array(),
            color: m.base_color,
            params: [m.metallic, m.roughness, 1., 0.],
            tex: [tex[0], tex[1], tex[2], 0],
            metallic_roughness: {
                let [offset, w, h] = self.atlas.pbr_region(m);
                [offset, w, h, u32::try_from(slot)?]
            },
            routing: [s.materials.bin(&m.shading)?, 0, 0, 0],
        })
    }
    pub(crate) fn texture_region(&self, id: Id) -> Option<[u32; 3]> {
        self.atlas.locations.get(&id).copied()
    }
    pub fn register(
        &mut self,
        instance: SurfaceInstance,
        geometry: Geometry,
        motion: Option<(motion::SurfaceHistory<'_>, MotionSource)>,
    ) -> Result<u32> {
        let refs = self.geometry_addresses(geometry)?;
        self.register_item(instance, refs, motion)
    }

    fn register_item(
        &mut self,
        instance: SurfaceInstance,
        refs: [u32; 4],
        motion: Option<(motion::SurfaceHistory<'_>, MotionSource)>,
    ) -> Result<u32> {
        let id = u32::try_from(self.items.len())?
            .checked_add(self.prefix.as_ref().map_or(0, |p| p.count))
            .ok_or_else(|| anyhow::anyhow!("surface ID overflow"))?;
        if let Some(table) = &mut self.motion {
            let (history, source) =
                motion.ok_or_else(|| anyhow::anyhow!("missing temporal surface registration"))?;
            table.register(history, source)?;
        }
        self.items.push(ShadeItem { instance, refs });
        Ok(id)
    }
    fn geometry_addresses(&mut self, geometry: Geometry) -> Result<[u32; 4]> {
        let cluster_word = match (geometry.clusters, geometry.pages) {
            (None, _) => 0,
            (Some(_), None) => 1,
            (Some(_), Some(pages)) => 2u32
                .checked_add(self.address(pages)?)
                .ok_or_else(|| anyhow::anyhow!("page table address slot overflow"))?,
        };
        Ok([
            self.address(geometry.vertices)?,
            self.address(geometry.indices)?,
            geometry
                .clusters
                .map(|r| self.address(r))
                .transpose()?
                .unwrap_or(0),
            cluster_word,
        ])
    }
    pub(crate) fn motion_address(&mut self, r: impl Into<AddressEntry>) -> Result<u32> {
        self.motion.as_mut().expect("temporal geometry").address(r)
    }
    pub(crate) fn address(&mut self, r: impl Into<AddressEntry>) -> Result<u32> {
        let entry = r.into();
        if let Some(i) = self.addresses.iter().position(|&v| v == entry) {
            return Ok(i.try_into()?);
        }
        let i = self.addresses.len().try_into()?;
        self.addresses.push(entry);
        Ok(i)
    }
}
pub(crate) fn raster_plain(
    g: &mut FrameGraph,
    t: &mut Targets,
    s: &Snapshot,
    surface: &SurfaceBuffers,
    item: u32,
) {
    raster_surface(
        g,
        t,
        s,
        surface,
        item,
        (
            Shader::Mesh(
                include_bytes!(concat!(env!("OUT_DIR"), "/plain.mesh.spv")),
                include_bytes!(concat!(env!("OUT_DIR"), "/visibility.frag.spv")),
            ),
            &[],
            None,
        ),
    );
}

pub(crate) fn raster_surface(
    g: &mut FrameGraph,
    t: &mut Targets,
    s: &Snapshot,
    surface: &SurfaceBuffers,
    item: u32,
    (shader, parameters, extra): (Shader, &[u8], Option<Resource>),
) {
    let mut bindings = vec![
        (surface.vertices, Access::Mesh),
        (surface.faces, Access::Mesh),
    ];
    bindings.extend(extra.map(|r| (r, Access::Mesh)));
    let mut push = vec![0; 16 - bindings.len() * 4];
    push.extend(bytemuck::bytes_of(
        &(s.view_projection() * surface.model).to_cols_array(),
    ));
    push.extend(item.to_ne_bytes());
    push.extend(surface.count.to_ne_bytes());
    push.extend(surface.vertex_offset.to_ne_bytes());
    push.extend_from_slice(parameters);
    let groups = surface.count.div_ceil(32);
    let program = Dispatch {
        shader,
        bindings,
        push,
    };
    g.pass(
        "Ordinary mesh visibility",
        Op::Draw {
            program,
            color: t.visibility,
            depth: t.depth,
            clear: t.clear,
            count: DrawCount::Mesh([groups.min(32768), groups.div_ceil(32768), 1]),
        },
    );
    t.clear = false;
}
impl VisibilityRenderer {
    pub(crate) fn build_with_atlas(&self, s: &Snapshot, atlas: Arc<Atlas>) -> Result<FrameGraph> {
        build_frame_with_post(
            s,
            atlas,
            |g, t| self.draw_subset(g, t, s, |_| true),
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
    }
}

impl VisibilityRenderer {
    pub(crate) fn prewarm_visibility_shaders(shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Mesh(spirv!("plain.mesh"), spirv!("visibility.frag")),
            Shader::Mesh(spirv!("alpha_mask.mesh"), spirv!("alpha_mask.frag")),
            Shader::Compute(spirv!("blend_bins.comp")),
            Shader::Compute(spirv!("blend_resolve.comp")),
            Shader::Compute(spirv!("blend_resolve_hdr.comp")),
            Shader::Compute(spirv!("blend_resolve_motion.comp")),
            Shader::Compute(spirv!("blend_resolve_hdr_motion.comp")),
            Shader::Compute(spirv!("ordinary_slots.comp")),
            Shader::Compute(spirv!("ordinary_placed.comp")),
            Shader::Compute(spirv!("surface_tail.comp")),
            Shader::Compute(spirv!("regional_surface_tail.comp")),
            Shader::Compute(spirv!("skin.comp")),
            Shader::Compute(spirv!("skin_previous.comp")),
            Shader::Compute(spirv!("ordinary_cull.comp")),
            Shader::Compute(spirv!("ordinary_work.comp")),
            Shader::Mesh(spirv!("ordinary.mesh"), spirv!("visibility.frag")),
            Shader::Compute(spirv!("allocate.comp")),
            Shader::Compute(spirv!("scatter.comp")),
            Shader::Compute(spirv!("classify.comp")),
            Shader::Compute(spirv!("classify_hdr.comp")),
            Shader::Compute(spirv!("tone_map.comp")),
            Shader::Compute(spirv!("surface_motion.comp")),
            Shader::Compute(spirv!("motion_view.comp")),
            Shader::Compute(spirv!("taa.comp")),
            Shader::Compute(spirv!("taa_hdr.comp")),
            Shader::Compute(spirv!("taa_store.comp")),
            Shader::Compute(spirv!("taa_store_hdr.comp")),
            Shader::Compute(spirv!("dlss_input.comp")),
            Shader::Compute(spirv!("dlss_input_hdr.comp")),
            Shader::Compute(spirv!("dlss_output.comp")),
            Shader::Compute(spirv!("vsm_mark.comp")),
            Shader::Compute(spirv!("vsm_actor_mark.comp")),
            Shader::Compute(spirv!("vsm_allocate.comp")),
            Shader::Compute(spirv!("vsm_clear.comp")),
            Shader::Compute(spirv!("vsm_raster_triangles.comp")),
            Shader::Compute(spirv!("vsm_raster_region.comp")),
            Shader::Compute(spirv!("city_vsm_resolve.comp")),
            Shader::Compute(spirv!("city_vsm_resolve_hdr.comp")),
            Shader::Compute(spirv!("regional_vsm_resolve.comp")),
            Shader::Compute(spirv!("regional_vsm_resolve_hdr.comp")),
            Shader::Compute(spirv!("count_region_visibility.comp")),
            Shader::Mesh(spirv!("district.mesh"), spirv!("visibility.frag")),
            Shader::Mesh(spirv!("district_partial.mesh"), spirv!("visibility.frag")),
        ]);
    }
}

impl Technique for VisibilityRenderer {
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        Self::prewarm_visibility_shaders(shaders);
    }
    fn build(&self, s: &Snapshot) -> Result<FrameGraph> {
        self.build_with_atlas(s, Atlas::cached(&s.scene)?)
    }
}

/// Scene-space effects operate at render resolution and must honor the color encoding.
#[derive(Clone, Copy)]
pub(crate) struct SceneLayers {
    pub ids: Resource,
    pub depth: Resource,
    pub color: post::ColorInput,
    pub has_backdrop: bool,
}
/// Display-space effects operate on packed output after reconstruction and tone mapping.
/// Visibility and depth keep their original render resolution.
#[derive(Clone, Copy)]
pub(crate) struct DisplayLayers {
    pub ids: Resource,
    pub depth: Resource,
    pub color: Resource,
}
pub(crate) fn build_frame_with_post(
    s: &Snapshot,
    atlas: Arc<Atlas>,
    build: impl FnOnce(&mut FrameGraph, &mut Targets) -> Result<()>,
    scene: impl FnOnce(&mut FrameGraph, SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    build_frame_with_lighting(
        s,
        atlas,
        build,
        |_, _| Ok(FrameLighting::default()),
        scene,
        display,
    )
}

pub(crate) fn build_frame_with_lighting(
    s: &Snapshot,
    atlas: Arc<Atlas>,
    build: impl FnOnce(&mut FrameGraph, &mut Targets) -> Result<()>,
    lighting: impl FnOnce(&mut FrameGraph, ResolveInputs) -> Result<FrameLighting>,
    scene: impl FnOnce(&mut FrameGraph, SceneLayers) -> Result<()>,
    display: impl FnOnce(&mut FrameGraph, DisplayLayers) -> Result<()>,
) -> Result<FrameGraph> {
    let mut g = FrameGraph::for_scene(s)?;
    g.display_extent = (s.output_extent() != s.extent).then(|| s.output_extent());
    let mut t = Targets {
        background: 0xff090d13,
        texture: g.asset_table(atlas.label, &atlas.pixels, atlas.editable),
        atlas,
        visibility: g.resource("Visibility IDs", Storage::Color),
        depth: g.resource("Scene depth", Storage::Depth),
        clear: true,
        items: vec![],
        ordinary: Default::default(),
        tables: None,
        shared_materials: None,
        full_upload: false,
        prefix: None,
        motion: s.temporal.as_ref().map(|_| motion::Table::default()),
        addresses: vec![],
        meshes: BTreeMap::new(),
        blended: Vec::new(),
    };
    let ray_view = rays::view(s);
    g.products.request_ray_proxies = ray_view.is_some();
    g.products.material_atlas = Some(t.texture);
    g.products.atlas_build = (t.atlas.revision, t.atlas.repacked);
    build(&mut g, &mut t)?;
    if let Some(mode) = ray_view {
        let output = rays::inspect(&mut g, s, mode)?;
        g.set_output(output);
        return Ok(g);
    }
    if t.clear {
        let empty = g.input("Empty vertices", vec![]);
        let idx = g.input("Empty indices", vec![]);
        raster_plain(
            &mut g,
            &mut t,
            s,
            &SurfaceBuffers::new(empty, idx, 0, Mat4::IDENTITY),
            0,
        );
    }
    let depth = t.depth;
    let atlas = t.texture;
    let blended = std::mem::take(&mut t.blended);
    let (inputs, color, lighting) = visibility::resolve(&mut g, t, s, lighting)?;
    g.products.visibility = Some(inputs.ids);
    if let Some(counted) = g.products.counted_region_surfaces.take() {
        counted.count(&mut g, inputs.ids);
    }
    g.products.depth = Some(depth);
    g.products.motion = inputs.motion;
    let mut color = post::ColorInput {
        resource: color,
        encoding: if lighting.linear_hdr {
            post::ColorEncoding::LinearRgba32
        } else {
            post::ColorEncoding::Bgra8
        },
    };
    scene(
        &mut g,
        SceneLayers {
            ids: inputs.ids,
            depth,
            color,
            has_backdrop: false,
        },
    )?;
    transparency::composite(&mut g, s, inputs, color, atlas, &blended)?;
    if let Some((motion, frame)) = inputs
        .motion
        .zip(s.temporal.as_ref())
        .filter(|(_, f)| f.has_post())
    {
        color = post::resolve(
            &mut g,
            frame,
            post::Inputs {
                color,
                depth,
                motion,
            },
        )?;
    }
    let color = if color.encoding == post::ColorEncoding::LinearRgba32 {
        visibility::tone_map(&mut g, color.resource)
    } else {
        color.resource
    };
    display(
        &mut g,
        DisplayLayers {
            ids: inputs.ids,
            depth,
            color,
        },
    )?;
    g.set_output(color);
    Ok(g)
}
mod tables;
mod transparency;
mod visibility;
pub(crate) mod vsm;
