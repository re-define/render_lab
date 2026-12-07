//! World-space queries share the published collision hierarchy. Fractions in [0, 1] are
//! measured along a finite segment. Layer masks and exclusions apply to all query types.
use super::*;
use crate::physics::{depenetrate_capsule, sweep_capsule};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub struct QueryFilter {
    pub layers: u32,
    pub exclude: Option<Id>,
    pub sensors: bool,
    pub solids: bool,
}

impl Default for QueryFilter {
    fn default() -> Self {
        Self {
            layers: u32::MAX,
            exclude: None,
            sensors: false,
            solids: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub entity: Id,
    /// Shape's surface witness in world metres.
    pub point: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
    pub depth: f32,
}

fn ray(a: Vec3, b: Vec3, m: Mat4) -> Option<(f32, Vec3)> {
    let inv = m.inverse();
    let p = inv.transform_point3(a);
    let d = inv.transform_vector3(b - a);
    let mut near = 0.;
    let mut far = 1f32;
    let mut normal = Vec3::ZERO;
    for i in 0..3 {
        if d[i].abs() < 1e-10 {
            if p[i].abs() > 0.5 {
                return None;
            }
            continue;
        }
        let l = (-0.5 - p[i]) / d[i];
        let h = (0.5 - p[i]) / d[i];
        let t = l.min(h);
        if t > near {
            near = t;
            normal = Vec3::AXES[i] * -d[i].signum()
        }
        far = far.min(l.max(h));
        if near > far {
            return None;
        }
    }
    if normal == Vec3::ZERO {
        let axis = if p.x.abs() >= p.y.abs().max(p.z.abs()) {
            0
        } else if p.y.abs() >= p.z.abs() {
            1
        } else {
            2
        };
        normal = Vec3::AXES[axis] * if p[axis] >= 0. { 1. } else { -1. };
    }
    Some((near, inv.transpose().transform_vector3(normal).normalize()))
}

enum Geometry {
    Box(Mat4),
    Capsule { sole: Vec3, shape: Capsule },
    Triangle([Vec3; 3]),
}

fn ray_capsule(a: Vec3, b: Vec3, sole: Vec3, shape: Capsule) -> Option<(f32, Vec3)> {
    let seg = b - a;
    let lo_y = sole.y + shape.radius;
    let hi_y = sole.y + shape.height - shape.radius;
    let r2 = shape.radius * shape.radius;
    let mut best: Option<(f32, Vec3)> = None;
    let mut consider = |t: f32, p: Vec3, c: Vec3| {
        if (0.0..=1.0).contains(&t) && best.is_none_or(|(bt, _)| t < bt) {
            let n = (p - c).try_normalize().unwrap_or(Vec3::Y);
            best = Some((t, n));
        }
    };
    let dx = seg.x;
    let dz = seg.z;
    let ox = a.x - sole.x;
    let oz = a.z - sole.z;
    let qa = dx * dx + dz * dz;
    if qa > 1e-10 {
        let qb = 2. * (ox * dx + oz * dz);
        let qc = ox * ox + oz * oz - r2;
        let disc = qb * qb - 4. * qa * qc;
        if disc >= 0. {
            let root = disc.sqrt();
            for t in [(-qb - root) / (2. * qa), (-qb + root) / (2. * qa)] {
                let p = a + seg * t;
                if (lo_y..=hi_y).contains(&p.y) {
                    consider(t, p, Vec3::new(sole.x, p.y, sole.z));
                }
            }
        }
    }
    let seg_len2 = seg.length_squared();
    if seg_len2 > 1e-10 {
        for cy in [lo_y, hi_y] {
            let c = Vec3::new(sole.x, cy, sole.z);
            let oc = a - c;
            let qb = 2. * oc.dot(seg);
            let qc = oc.length_squared() - r2;
            let disc = qb * qb - 4. * seg_len2 * qc;
            if disc >= 0. {
                let root = disc.sqrt();
                for t in [
                    (-qb - root) / (2. * seg_len2),
                    (-qb + root) / (2. * seg_len2),
                ] {
                    consider(t, a + seg * t, c);
                }
            }
        }
    }
    best
}

fn capsule_capsule_contact(
    a_sole: Vec3,
    sa: Capsule,
    b_sole: Vec3,
    sb: Capsule,
) -> Option<(Vec3, f32, Vec3)> {
    let la = a_sole.y + sa.radius;
    let ha = a_sole.y + sa.height - sa.radius;
    let lb = b_sole.y + sb.radius;
    let hb = b_sole.y + sb.height - sb.radius;
    let ay = ((la.max(lb) + ha.min(hb)) * 0.5).clamp(la, ha);
    let by = ay.clamp(lb, hb);
    let pa = Vec3::new(a_sole.x, ay, a_sole.z);
    let pb = Vec3::new(b_sole.x, by, b_sole.z);
    let delta = pa - pb;
    let depth = sa.radius + sb.radius - delta.length();
    let n = delta.try_normalize().unwrap_or(Vec3::Y);
    (depth > 0.).then(|| (n, depth, pb + n * sb.radius))
}

impl CollisionWorld {
    fn hits(
        &self,
        area: Bounds,
        filter: QueryFilter,
        mut hit: impl FnMut(Id, Geometry) -> Option<Hit>,
    ) -> Vec<Hit> {
        let mut hits = Vec::new();
        self.hierarchy.query(area, |i| {
            let shape = self.binding.boxes[i];
            let p = self.boxes[i];
            if !p.active
                || filter.exclude == Some(shape.id)
                || shape.collider.layers & filter.layers == 0
            {
                return;
            }
            if !(filter.solids && shape.collider.surface.physical()
                || filter.sensors && shape.collider.surface == BoxSurface::Sensor)
            {
                return;
            }
            if let Some(h) = hit(shape.id, Geometry::Box(p.world)) {
                hits.push(h)
            }
        });
        if filter.solids {
            for c in self.capsules.iter() {
                if !c.active || filter.exclude == Some(c.id) || c.capsule.mask & filter.layers == 0
                {
                    continue;
                }
                let r = Vec3::new(c.capsule.radius, 0., c.capsule.radius);
                let cb = Bounds {
                    lo: c.sole - r,
                    hi: c.sole + r + Vec3::Y * c.capsule.height,
                };
                if cb.hi.cmpge(area.lo).all()
                    && area.hi.cmpge(cb.lo).all()
                    && let Some(h) = hit(
                        c.id,
                        Geometry::Capsule {
                            sole: c.sole,
                            shape: c.capsule,
                        },
                    )
                {
                    hits.push(h);
                }
            }
            self.visit_terrain(
                Mat4::IDENTITY,
                area,
                area,
                filter.layers,
                filter.exclude,
                |id, _, tri| {
                    if let Some(h) = hit(id, Geometry::Triangle(tri)) {
                        hits.push(h)
                    }
                },
            );
        }
        hits.sort_by(|a, b| {
            a.fraction
                .total_cmp(&b.fraction)
                .then(a.entity.cmp(&b.entity))
        });
        hits
    }

    pub fn ray_cast(&self, start: Vec3, end: Vec3, filter: QueryFilter) -> Option<Hit> {
        if !start.is_finite() || !end.is_finite() {
            return None;
        }
        self.hits(
            Bounds {
                lo: start.min(end),
                hi: start.max(end),
            },
            filter,
            |entity, m| {
                let (fraction, normal) = match m {
                    Geometry::Box(m) => ray(start, end, m),
                    Geometry::Capsule { sole, shape } => ray_capsule(start, end, sole, shape),
                    Geometry::Triangle(t) => crate::physics::heightfield::cast_ray(start, end, t),
                }?;
                Some(Hit {
                    entity,
                    point: start.lerp(end, fraction),
                    normal,
                    fraction,
                    depth: 0.,
                })
            },
        )
        .into_iter()
        .next()
    }

    /// Sweep a world-up capsule, specified by its sole, against the current snapshot.
    pub fn capsule_cast(
        &self,
        shape: Capsule,
        start: Vec3,
        end: Vec3,
        mut filter: QueryFilter,
    ) -> Option<Hit> {
        if shape.validate().is_err() || !start.is_finite() || !end.is_finite() {
            return None;
        }
        filter.layers &= shape.mask;
        self.hits(capsule_bounds(shape, start, end), filter, |entity, m| {
            let m = match m {
                Geometry::Box(m) => m,
                Geometry::Capsule { sole, shape: other } => {
                    if let Some((normal, depth, point)) =
                        capsule_capsule_contact(start, shape, sole, other)
                    {
                        return Some(Hit {
                            entity,
                            point,
                            normal,
                            fraction: 0.,
                            depth,
                        });
                    }
                    let inflated = Capsule {
                        radius: shape.radius + other.radius,
                        height: shape.height + other.height - 2. * shape.radius,
                        mask: other.mask,
                    };
                    let shifted_sole =
                        Vec3::new(sole.x, sole.y - (shape.height - 2. * shape.radius), sole.z);
                    let (fraction, normal) = ray_capsule(
                        start + Vec3::Y * shape.radius,
                        end + Vec3::Y * shape.radius,
                        shifted_sole,
                        inflated,
                    )?;
                    let hit_sole = start.lerp(end, fraction);
                    return Some(Hit {
                        entity,
                        point: hit_sole + Vec3::Y * shape.radius - normal * shape.radius,
                        normal,
                        fraction,
                        depth: 0.,
                    });
                }
                Geometry::Triangle(tri) => {
                    let (fraction, normal, point, depth) =
                        crate::physics::heightfield::sweep_triangle(shape, start, end, tri)?;
                    return Some(Hit {
                        entity,
                        point,
                        normal,
                        fraction,
                        depth,
                    });
                }
            };
            let (fraction, normal, depth) =
                if let Some((n, d)) = depenetrate_capsule(shape, start, m) {
                    (0., n, d)
                } else {
                    let (f, n) = sweep_capsule(shape, start, end, m, Vec3::ZERO)?;
                    (f, n, 0.)
                };
            let point = surface_point(shape, start.lerp(end, fraction), normal, depth, m);
            Some(Hit {
                entity,
                point,
                normal,
                fraction,
                depth,
            })
        })
        .into_iter()
        .next()
    }

    pub fn overlap_capsule(&self, shape: Capsule, sole: Vec3, mut filter: QueryFilter) -> Vec<Hit> {
        if shape.validate().is_err() || !sole.is_finite() {
            return vec![];
        }
        filter.layers &= shape.mask;
        self.hits(capsule_bounds(shape, sole, sole), filter, |entity, m| {
            let m = match m {
                Geometry::Box(m) => m,
                Geometry::Capsule {
                    sole: other_sole,
                    shape: other,
                } => {
                    let (normal, depth, point) =
                        capsule_capsule_contact(sole, shape, other_sole, other)?;
                    return Some(Hit {
                        entity,
                        point,
                        normal,
                        fraction: 0.,
                        depth,
                    });
                }
                Geometry::Triangle(tri) => {
                    let (gap, normal, point) =
                        crate::physics::heightfield::capsule_contact(shape, sole, tri);
                    return (gap < -1e-5).then_some(Hit {
                        entity,
                        point,
                        normal,
                        depth: -gap,
                        fraction: 0.,
                    });
                }
            };
            let (normal, depth) = depenetrate_capsule(shape, sole, m)?;
            Some(Hit {
                entity,
                point: surface_point(shape, sole, normal, depth, m),
                normal,
                fraction: 0.,
                depth,
            })
        })
    }
}

fn capsule_bounds(shape: Capsule, start: Vec3, end: Vec3) -> Bounds {
    let r = Vec3::new(shape.radius, 0., shape.radius);
    Bounds {
        lo: start.min(end) - r,
        hi: start.max(end) + r + Vec3::Y * shape.height,
    }
}

fn surface_point(shape: Capsule, at: Vec3, n: Vec3, depth: f32, m: Mat4) -> Vec3 {
    let bottom = at.y + shape.radius;
    let top = at.y + shape.height - shape.radius;
    let y = if n.y > 1e-5 {
        bottom
    } else if n.y < -1e-5 {
        top
    } else {
        m.w_axis.y.clamp(bottom, top)
    };
    at.with_y(y) - n * (shape.radius - depth)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorPhase {
    Enter,
    Stay,
    Exit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SensorEvent {
    pub sensor: Id,
    pub phase: SensorPhase,
}

/// Persist with the moving actor, so a restored overlap continues with Stay.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SensorTracker {
    previous: BTreeSet<Id>,
    /// Notifications from the last live step. The overlap set alone continues across checkpoints.
    #[serde(skip)]
    pub events: Vec<SensorEvent>,
}

impl SensorTracker {
    pub fn update(
        &mut self,
        query: &CollisionWorld,
        actor: Id,
        capsule: Capsule,
        world_sole: Vec3,
    ) {
        let filter = QueryFilter {
            layers: capsule.mask,
            exclude: Some(actor),
            sensors: true,
            solids: false,
        };
        let current = query
            .overlap_capsule(capsule, world_sole, filter)
            .into_iter()
            .map(|h| h.entity)
            .collect::<BTreeSet<_>>();
        self.events.clear();
        for &sensor in self.previous.union(&current) {
            let phase = match (self.previous.contains(&sensor), current.contains(&sensor)) {
                (true, true) => SensorPhase::Stay,
                (true, false) => SensorPhase::Exit,
                _ => SensorPhase::Enter,
            };
            self.events.push(SensorEvent { sensor, phase });
        }
        self.previous = current;
    }

    pub(crate) fn remap(&mut self, map: impl Fn(Id) -> Id) {
        self.previous = self.previous.iter().copied().map(&map).collect();
        for e in &mut self.events {
            e.sensor = map(e.sensor)
        }
    }
}

/// Publish a world query for gameplay systems even in scenes without a mover clock.
pub const WORLD_QUERY: &str = "engine.physics.world_query";

pub fn register_queries(
    schedule: &mut crate::sim::Schedule,
    domain: crate::sim::FixedDomain,
) -> Result<()> {
    use crate::sim::SimulationData::{Component, Hierarchy, LocalTransformsById, Resource};
    register_dynamic(
        schedule,
        CollisionPublisherSpec {
            domain,
            resource_key: WORLD_QUERY,
            actor_component: COLLIDER,
            after: &[],
            reads: &[
                Hierarchy,
                LocalTransformsById,
                Component(COLLIDER),
                Component(crate::physics::CAPSULE),
                Component(HEIGHTFIELD),
                Component(MOTION_POLICY),
                Component(TURNTABLE),
                Resource(WORLD_QUERY),
            ],
            writes: &[Resource(WORLD_QUERY)],
        },
    )
}
