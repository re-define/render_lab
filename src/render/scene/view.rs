use super::{RenderScene, SceneExtractor};
use crate::{
    render::{MaterialPrograms, geometry::vertex_matrix, post},
    scene::{Entity, Id, World},
};
use anyhow::{Context, Result};
use glam::{Mat4, Vec3};
use std::{collections::BTreeMap, sync::Arc};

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
    pub fn look_at(eye: Vec3, target: Vec3, near_floor: f32) -> Self {
        let arm = eye - target;
        let distance = arm.length().max(0.05);
        Self {
            target,
            distance,
            yaw: arm.x.atan2(arm.z),
            pitch: (arm.y / distance).clamp(-0.999, 0.999).asin(),
            near_floor,
        }
    }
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
                let mesh = world
                    .resolve_mesh(i.mesh)
                    .context("missing instance mesh")?;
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
/// Stable identifier for an active render viewport within a world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ViewId(pub u32);

impl ViewId {
    pub const PRIMARY: Self = Self(0);
    pub const SECONDARY: Self = Self(1);
}

pub struct Snapshot {
    pub selected: Option<Id>,
    pub region_origin: [i64; 2],
    pub view_id: ViewId,
    pub world_epoch: u64,
    /// Simulation frame delta time in seconds (`0.0` when paused).
    pub delta_time: f32,
    /// Monotonic world/engine elapsed time in seconds.
    pub world_time: f64,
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
    pub(crate) fn hlod_handoff(&self) -> f32 {
        if self.region_holes.is_none() {
            return 0.;
        }
        let width = self
            .scene
            .setting(crate::scene::regions::HLOD_HANDOFF)
            .and_then(|v| v.as_f64())
            .unwrap_or(0.) as f32;
        width.max(0.).min(self.region_visual_radius.unwrap_or(0.))
    }

    pub fn new(
        world: &World,
        camera: Camera,
        extent: [u32; 2],
        materials: Arc<MaterialPrograms>,
    ) -> Result<Self> {
        SceneExtractor::default().snapshot(world, camera, extent, materials)
    }

    /// A second view reads the same extracted scene, with its own camera and temporal sequence.
    pub fn for_camera(&self, camera: Camera, extent: [u32; 2]) -> Self {
        Self {
            region_origin: self.region_origin,
            view_id: ViewId::SECONDARY,
            world_epoch: self.world_epoch,
            delta_time: self.delta_time,
            world_time: self.world_time,
            secondary_view: true,
            selected: None,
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
