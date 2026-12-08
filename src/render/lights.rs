use super::*;
use std::hash::{DefaultHasher, Hash, Hasher};

const LIGHT_KIND_DIRECTIONAL: f32 = 0.0;
const LIGHT_KIND_POINT: f32 = 1.0;
const LIGHT_KIND_SPOT: f32 = 2.0;
const LIGHT_KIND_RECT: f32 = 3.0;
const LIGHT_KIND_DISK: f32 = 4.0;
const LIGHT_KIND_TUBE: f32 = 5.0;
const LIGHT_KIND_HEMISPHERE: f32 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderLight {
    pub id: Id,
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub tangent: Vec3,
    pub radiance: [f32; 3],
    pub ground_radiance: [f32; 3],
    pub angular_radius_degrees: f32,
    pub sky_fraction: f32,
}

fn orthonormal_tangent(world: Mat4, normal: Vec3) -> Vec3 {
    let raw = world.transform_vector3(Vec3::X);
    let ortho = raw - normal * raw.dot(normal);
    if ortho.length_squared() > 1e-8 {
        ortho.normalize()
    } else {
        let fallback = if normal.y.abs() < 0.98 {
            Vec3::Y
        } else {
            Vec3::X
        };
        fallback.cross(normal).normalize()
    }
}

impl RenderLight {
    pub(super) fn extract(id: Id, light: Light, world: Mat4) -> Self {
        let position = if light.kind.is_infinite() {
            Vec3::ZERO
        } else {
            world.w_axis.truncate()
        };
        let (direction, tangent) = match light.kind {
            LightKind::Directional | LightKind::Spot { .. } => {
                (world.transform_vector3(Vec3::NEG_Z).normalize(), Vec3::ZERO)
            }
            LightKind::Point { .. } => (Vec3::ZERO, Vec3::ZERO),
            LightKind::RectArea { .. } | LightKind::DiskArea { .. } => {
                let normal = world.transform_vector3(Vec3::NEG_Z).normalize();
                (normal, orthonormal_tangent(world, normal))
            }
            LightKind::TubeArea { .. } => {
                (world.transform_vector3(Vec3::X).normalize(), Vec3::ZERO)
            }
            LightKind::Hemisphere { .. } => {
                (world.transform_vector3(Vec3::Y).normalize(), Vec3::ZERO)
            }
        };
        let ground_radiance = match light.kind {
            LightKind::Hemisphere { ground_color } => ground_color.map(|c| c * light.intensity),
            _ => [0.; 3],
        };
        Self {
            id,
            kind: light.kind,
            position,
            direction,
            tangent,
            angular_radius_degrees: light.angular_radius_degrees,
            sky_fraction: light.sky_fraction,
            radiance: light.color.map(|c| c * light.intensity),
            ground_radiance,
        }
    }
}

/// 64-byte (4 × `float4`, single cache line) GPU record consumed by `shaders/common/scene_lights.slang`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLight {
    /// `xyz` = world position (`0` for infinite lights), `w` = `LIGHT_KIND_*`.
    position_kind: [f32; 4],
    /// - Directional: `xyz = -direction` (toward light), `w = sin(angular_radius)`
    /// - Point/Sphere: `xyz = 0`, `w = range`
    /// - Spot: `xyz = forward` (beam axis), `w = range`
    /// - RectArea/DiskArea: `xyz = emitter normal`, `w = range`
    /// - TubeArea: `xyz = unit tube axis (+X)`, `w = range`
    /// - Hemisphere: `xyz = unit sky up (+Y)`, `w = 0`
    direction_range: [f32; 4],
    /// `rgb` = linear radiance (`color * intensity`);
    /// `w` = Directional `sky_fraction`, Rect/Disk `two_sided` (`0`/`1`), Point/Spot/Tube `radius`.
    radiance: [f32; 4],
    /// Per-kind shape/aux parameters:
    /// - Spot: `[cos_inner, cos_outer, 0, 0]`
    /// - RectArea: `[tangent * half_w, half_h]`
    /// - DiskArea: `[tangent.xyz, radius]`
    /// - TubeArea: `[half_length, 0, 0, 0]`
    /// - Hemisphere: `[ground_radiance.rgb, 0]`
    shape: [f32; 4],
}

impl GpuLight {
    /// A zero range is used for the legacy unbounded benchmark lamps.
    fn point(position: Vec3, radiance: Vec3, range: f32, radius: f32) -> Self {
        Self {
            position_kind: position.extend(LIGHT_KIND_POINT).into(),
            direction_range: [0., 0., 0., range],
            radiance: radiance.extend(radius).into(),
            shape: [0.; 4],
        }
    }
}

impl From<&RenderLight> for GpuLight {
    fn from(light: &RenderLight) -> Self {
        let radiance = Vec3::from(light.radiance);
        match light.kind {
            LightKind::Point { range, radius } => {
                Self::point(light.position, radiance, range, radius)
            }
            LightKind::Directional => Self {
                position_kind: [0., 0., 0., LIGHT_KIND_DIRECTIONAL],
                direction_range: (-light.direction)
                    .extend(light.angular_radius_degrees.to_radians().sin())
                    .into(),
                radiance: radiance.extend(light.sky_fraction).into(),
                shape: [0.; 4],
            },
            LightKind::Spot {
                range,
                inner_cone_degrees,
                outer_cone_degrees,
                radius,
            } => Self {
                position_kind: light.position.extend(LIGHT_KIND_SPOT).into(),
                direction_range: light.direction.extend(range).into(),
                radiance: radiance.extend(radius).into(),
                shape: [
                    inner_cone_degrees.to_radians().cos(),
                    outer_cone_degrees.to_radians().cos(),
                    0.,
                    0.,
                ],
            },
            LightKind::RectArea {
                width,
                height,
                range,
                two_sided,
            } => Self {
                position_kind: light.position.extend(LIGHT_KIND_RECT).into(),
                direction_range: light.direction.extend(range).into(),
                radiance: radiance.extend(if two_sided { 1. } else { 0. }).into(),
                shape: (light.tangent * (0.5 * width)).extend(0.5 * height).into(),
            },
            LightKind::DiskArea {
                radius,
                range,
                two_sided,
            } => Self {
                position_kind: light.position.extend(LIGHT_KIND_DISK).into(),
                direction_range: light.direction.extend(range).into(),
                radiance: radiance.extend(if two_sided { 1. } else { 0. }).into(),
                shape: light.tangent.extend(radius).into(),
            },
            LightKind::TubeArea {
                length,
                radius,
                range,
            } => Self {
                position_kind: light.position.extend(LIGHT_KIND_TUBE).into(),
                direction_range: light.direction.extend(range).into(),
                radiance: radiance.extend(radius).into(),
                shape: [0.5 * length, 0., 0., 0.],
            },
            LightKind::Hemisphere { .. } => Self {
                position_kind: [0., 0., 0., LIGHT_KIND_HEMISPHERE],
                direction_range: light.direction.extend(0.).into(),
                radiance: radiance.extend(0.).into(),
                shape: [
                    light.ground_radiance[0],
                    light.ground_radiance[1],
                    light.ground_radiance[2],
                    0.,
                ],
            },
        }
    }
}

fn pack_lights(lights: &[GpuLight]) -> Arc<[u8]> {
    let mut packed = Vec::with_capacity(16 + size_of_val(lights));
    packed.extend_from_slice(bytemuck::bytes_of(&[lights.len() as u32, 0, 0, 0]));
    packed.extend_from_slice(bytemuck::cast_slice(lights));
    packed.into()
}

/// Immutable shader records. All consumers of a table in one frame share a graph resource.
#[derive(Clone)]
pub(crate) struct LightTable {
    label: &'static str,
    bytes: Arc<[u8]>,
    count: u32,
}

#[derive(Default)]
pub(crate) struct LightBindings(Vec<(Arc<[u8]>, Resource)>);

impl LightTable {
    pub(crate) fn points(points: impl Iterator<Item = (Vec3, Vec3, f32)>) -> Self {
        let lights: Vec<_> = points
            .map(|(p, energy, range)| GpuLight::point(p, energy, range, 0.))
            .collect();
        let count = u32::try_from(lights.len()).unwrap_or(u32::MAX);
        Self {
            label: "Point light table",
            bytes: pack_lights(&lights),
            count,
        }
    }

    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn bind(&self, graph: &mut FrameGraph) -> Resource {
        if let Some((_, resource)) = graph
            .lights
            .0
            .iter()
            .find(|(bytes, _)| Arc::ptr_eq(bytes, &self.bytes))
        {
            return *resource;
        }
        let resource = graph.resident_input(self.label, self.bytes.clone());
        graph.lights.0.push((self.bytes.clone(), resource));
        resource
    }
}

#[derive(Clone)]
pub(crate) struct SceneLights {
    /// An authored table remains selected when every light is disabled.
    pub present: bool,
    pub(super) entries: Vec<RenderLight>,
    table: LightTable,
    pub signature: u64,
    pub diffuse_sky: [f32; 4],
}

impl SceneLights {
    pub(crate) fn bind(&self, graph: &mut FrameGraph) -> Resource {
        self.table.bind(graph)
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        self.table.bytes()
    }

    fn hash(light: &RenderLight) -> u64 {
        let mut hash = DefaultHasher::new();
        light.id.hash(&mut hash);
        bytemuck::bytes_of(&GpuLight::from(light)).hash(&mut hash);
        hash.finish()
    }

    pub(super) fn entry(&self, id: Id) -> Option<&RenderLight> {
        self.entries
            .binary_search_by_key(&id, |light| light.id)
            .ok()
            .map(|i| &self.entries[i])
    }

    pub(super) fn update(&mut self, changes: Vec<(Id, Option<RenderLight>)>) {
        let mut layout_changed = false;
        let mut sky_changed = false;
        for (id, new) in changes {
            let at = self.entries.binary_search_by_key(&id, |light| light.id);
            if let Ok(i) = at {
                let old = &self.entries[i];
                self.signature ^= Self::hash(old);
                sky_changed |= old.kind == LightKind::Directional && old.sky_fraction != 0.;
            }
            if let Some(new) = new {
                self.signature ^= Self::hash(&new);
                sky_changed |= new.kind == LightKind::Directional && new.sky_fraction != 0.;
                match at {
                    Ok(i) => {
                        self.entries[i] = new;
                        if !layout_changed {
                            let stride = size_of::<GpuLight>();
                            let start = 16 + stride * i;
                            Arc::make_mut(&mut self.table.bytes)[start..start + stride]
                                .copy_from_slice(bytemuck::bytes_of(&GpuLight::from(&new)));
                        }
                    }
                    Err(i) => {
                        self.entries.insert(i, new);
                        layout_changed = true;
                    }
                }
            } else if let Ok(i) = at {
                self.entries.remove(i);
                layout_changed = true;
            }
        }
        if layout_changed {
            self.table.count = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
            self.table.bytes =
                pack_lights(&self.entries.iter().map(GpuLight::from).collect::<Vec<_>>());
        }
        if sky_changed {
            self.diffuse_sky = Self::sky(&self.entries);
        }
    }

    fn sky(entries: &[RenderLight]) -> [f32; 4] {
        entries
            .iter()
            .filter(|l| l.kind == LightKind::Directional)
            .map(|l| Vec3::from(l.radiance) * l.sky_fraction)
            .sum::<Vec3>()
            .extend(0.)
            .to_array()
    }

    pub(super) fn rebased(&self, shift: Vec3) -> Self {
        if shift == Vec3::ZERO || self.entries.iter().all(|l| l.kind.is_infinite()) {
            return self.clone();
        }
        let entries: Vec<RenderLight> = self
            .entries
            .iter()
            .copied()
            .map(|mut l| {
                if !l.kind.is_infinite() {
                    l.position -= shift;
                }
                l
            })
            .collect();
        Self::new(self.present, entries)
    }

    pub(super) fn new(present: bool, entries: Vec<RenderLight>) -> Self {
        let bytes = pack_lights(&entries.iter().map(GpuLight::from).collect::<Vec<_>>());
        let signature = entries.iter().fold(0, |sum, light| sum ^ Self::hash(light));
        let diffuse_sky = Self::sky(&entries);
        let count = u32::try_from(entries.len()).unwrap_or(u32::MAX);
        Self {
            present,
            entries,
            table: LightTable {
                label: "Scene light instances",
                bytes,
                count,
            },
            signature,
            diffuse_sky,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_ids_survive_slot_shifts_and_in_flight_snapshots() {
        let point = |id| RenderLight::extract(id, Light::point([1.; 3], 1., 5.), Mat4::IDENTITY);
        let old = SceneLights::new(true, vec![point(2), point(3), point(4)]);
        let mut current = old.clone();
        let moved = RenderLight {
            position: Vec3::X,
            ..point(3)
        };
        let brighter = RenderLight {
            radiance: [2.; 3],
            ..point(4)
        };
        current.update(vec![
            (1, Some(point(1))),
            (2, None),
            (3, Some(moved)),
            (4, Some(brighter)),
        ]);
        assert_eq!(current.entries, vec![point(1), moved, brighter]);
        let mut g = FrameGraph::new([1; 2]);
        let prior = old.bind(&mut g);
        let next = current.bind(&mut g);
        assert_ne!(prior, next);
        assert_eq!(old.bind(&mut g), prior);
        assert_eq!(current.bind(&mut g), next);
        assert_eq!(g.resources.len(), 2);
        assert_eq!(old.entries[1], point(3));
    }

    #[test]
    fn gpu_light_layout_and_rebasing_cover_all_light_kinds() -> Result<()> {
        assert_eq!(size_of::<GpuLight>(), 64);
        let sun = RenderLight::extract(1, Light::directional([1., 0.9, 0.8], 2.0), Mat4::IDENTITY);
        let sphere = RenderLight::extract(
            2,
            Light::sphere([1., 0.5, 0.2], 6.0, 12.0, 0.4),
            Mat4::from_translation(Vec3::new(10., 2., 3.)),
        );
        let spot = RenderLight::extract(
            3,
            Light::spot([0.8, 0.9, 1.0], 15.0, 20.0, 15., 35.).with_radius(0.15),
            Light::placed(Vec3::new(4., 5., 6.), Vec3::NEG_Y)?,
        );
        let rect = RenderLight::extract(
            4,
            Light::rect_area([1., 1., 1.], 8.0, 3.0, 2.0, 14.0).with_two_sided(true),
            Light::placed(Vec3::new(-2., 4., 1.), Vec3::NEG_Y)?,
        );
        let disk = RenderLight::extract(
            5,
            Light::disk_area([0.9, 1., 0.8], 10.0, 0.75, 16.0),
            Light::placed(Vec3::new(1., 3., -2.), Vec3::NEG_Y)?,
        );
        let tube = RenderLight::extract(
            6,
            Light::tube_area([0.6, 0.8, 1.0], 5.0, 4.0, 0.1, 15.0),
            Mat4::from_translation(Vec3::new(0., 3., 5.)) * Light::aiming_axis(Vec3::Z)?,
        );
        let hemi = RenderLight::extract(
            7,
            Light::hemisphere([0.5, 0.7, 1.0], [0.2, 0.15, 0.1], 2.0),
            Mat4::IDENTITY,
        );
        let lights = SceneLights::new(true, vec![sun, sphere, spot, rect, disk, tube, hemi]);
        assert_eq!(lights.table.bytes.len(), 16 + 7 * 64);

        let gpu_rect = GpuLight::from(&rect);
        assert_eq!(gpu_rect.position_kind[3], LIGHT_KIND_RECT);
        assert!((Vec3::from_slice(&gpu_rect.shape[..3]).length() - 1.5).abs() < 1e-5);
        assert!((gpu_rect.shape[3] - 1.0).abs() < 1e-5);
        assert_eq!(gpu_rect.radiance[3], 1.0);

        let gpu_hemi = GpuLight::from(&hemi);
        assert_eq!(gpu_hemi.position_kind[3], LIGHT_KIND_HEMISPHERE);
        assert!((gpu_hemi.shape[0] - 0.4).abs() < 1e-5);
        assert!((gpu_hemi.shape[1] - 0.3).abs() < 1e-5);
        assert!((gpu_hemi.shape[2] - 0.2).abs() < 1e-5);

        let shift = Vec3::new(100., 0., -50.);
        let rebased = lights.rebased(shift);
        assert_eq!(rebased.entries[0].position, Vec3::ZERO); // Directional unshifted
        assert_eq!(rebased.entries[6].position, Vec3::ZERO); // Hemisphere unshifted
        for i in 1..6 {
            assert_eq!(
                rebased.entries[i].position,
                lights.entries[i].position - shift
            );
        }
        Ok(())
    }
}
