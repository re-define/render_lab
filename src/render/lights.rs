use super::*;
use std::hash::{DefaultHasher, Hash, Hasher};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderLight {
    pub id: Id,
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub radiance: [f32; 3],
    pub angular_radius_degrees: f32,
    pub sky_fraction: f32,
}

impl RenderLight {
    pub(super) fn extract(id: Id, light: Light, world: Mat4) -> Self {
        let directional = light.kind == LightKind::Directional;
        Self {
            id,
            kind: light.kind,
            position: if directional {
                Vec3::ZERO
            } else {
                world.w_axis.truncate()
            },
            direction: if directional {
                world.transform_vector3(Vec3::NEG_Z).normalize()
            } else {
                Vec3::ZERO
            },
            angular_radius_degrees: light.angular_radius_degrees,
            sky_fraction: light.sky_fraction,
            radiance: light.color.map(|c| c * light.intensity),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLight {
    position_kind: [f32; 4],
    direction_range: [f32; 4],
    radiance: [f32; 4],
}

impl GpuLight {
    /// A zero range is used for the legacy unbounded benchmark lamps.
    fn point(position: Vec3, radiance: Vec3, range: f32) -> Self {
        Self {
            position_kind: position.extend(1.).into(),
            direction_range: [0., 0., 0., range],
            radiance: radiance.extend(0.).into(),
        }
    }
}

impl From<&RenderLight> for GpuLight {
    fn from(light: &RenderLight) -> Self {
        let radiance = Vec3::from(light.radiance);
        match light.kind {
            LightKind::Point { range } => Self::point(light.position, radiance, range),
            LightKind::Directional => Self {
                position_kind: [0.; 4],
                direction_range: (-light.direction)
                    .extend(light.angular_radius_degrees.to_radians().sin())
                    .into(),
                radiance: radiance.extend(light.sky_fraction).into(),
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
}

#[derive(Default)]
pub(crate) struct LightBindings(Vec<(Arc<[u8]>, Resource)>);

impl LightTable {
    pub(crate) fn points(points: impl Iterator<Item = (Vec3, Vec3, f32)>) -> Self {
        let lights: Vec<_> = points
            .map(|(p, energy, range)| GpuLight::point(p, energy, range))
            .collect();
        Self {
            label: "Point light table",
            bytes: pack_lights(&lights),
        }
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

/// Changes between two published snapshots, keyed by entity ID independently of GPU array slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightChange {
    Added,
    Removed,
    Updated { spatial: bool, radiometric: bool },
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

    pub(super) fn changes_since(&self, previous: &Self, mut visit: impl FnMut(Id, LightChange)) {
        if std::ptr::eq(self, previous) {
            return;
        }
        let mut old = previous.entries.iter().peekable();
        let mut new = self.entries.iter().peekable();
        while let (Some(a), Some(b)) = (old.peek(), new.peek()) {
            match a.id.cmp(&b.id) {
                std::cmp::Ordering::Less => {
                    visit(a.id, LightChange::Removed);
                    old.next();
                }
                std::cmp::Ordering::Greater => {
                    visit(b.id, LightChange::Added);
                    new.next();
                }
                std::cmp::Ordering::Equal => {
                    if a != b {
                        let spatial = a.kind != b.kind
                            || a.position != b.position
                            || a.direction != b.direction
                            || a.angular_radius_degrees != b.angular_radius_degrees;
                        let radiometric =
                            a.radiance != b.radiance || a.sky_fraction != b.sky_fraction;
                        visit(
                            a.id,
                            LightChange::Updated {
                                spatial,
                                radiometric,
                            },
                        );
                    }
                    old.next();
                    new.next();
                }
            }
        }
        for a in old {
            visit(a.id, LightChange::Removed);
        }
        for b in new {
            visit(b.id, LightChange::Added);
        }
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
                sky_changed |= old.sky_fraction != 0.;
            }
            if let Some(new) = new {
                self.signature ^= Self::hash(&new);
                sky_changed |= new.sky_fraction != 0.;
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
            .map(|l| Vec3::from(l.radiance) * l.sky_fraction)
            .sum::<Vec3>()
            .extend(0.)
            .to_array()
    }

    pub(super) fn new(present: bool, entries: Vec<RenderLight>) -> Self {
        let bytes = pack_lights(&entries.iter().map(GpuLight::from).collect::<Vec<_>>());
        let signature = entries.iter().fold(0, |sum, light| sum ^ Self::hash(light));
        let diffuse_sky = Self::sky(&entries);
        Self {
            present,
            entries,
            table: LightTable {
                label: "Scene light instances",
                bytes,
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
        let mut changes = Vec::new();
        current.changes_since(&old, |id, change| changes.push((id, change)));
        assert_eq!(
            changes,
            vec![
                (1, LightChange::Added),
                (2, LightChange::Removed),
                (
                    3,
                    LightChange::Updated {
                        spatial: true,
                        radiometric: false
                    }
                ),
                (
                    4,
                    LightChange::Updated {
                        spatial: false,
                        radiometric: true
                    }
                ),
            ]
        );
        let mut g = FrameGraph::new([1; 2]);
        let prior = old.bind(&mut g);
        let next = current.bind(&mut g);
        assert_ne!(prior, next);
        assert_eq!(old.bind(&mut g), prior);
        assert_eq!(current.bind(&mut g), next);
        assert_eq!(g.resources.len(), 2);
        assert_eq!(old.entries[1], point(3));
    }
}
