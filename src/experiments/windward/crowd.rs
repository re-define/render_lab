//! Pedestrians use the region actor lifecycle. The same authored ID and articulated mesh
//! are drawn by the cluster renderer before promotion, while walking, and after demotion.
use super::{CellParts, place, worker_rig};
use crate::{
    assets::primitives,
    engine::{
        Schedule, SimulationData::Component, SimulationSystem, SystemAccess, SystemContext,
        SystemOrder,
    },
    movement::character::{
        CHARACTER_BODY, CharacterBody, RESOLVED, ResolvedMotion,
        control::{PLANAR_INTENT, PlanarIntent},
    },
    render::{Camera, clusters::RegionClusterBinding},
    scene::{
        Entity, Id, MotionPolicy, World,
        regions::{PROXY_MESH, Placement, Prototype, Proxy, ProxyMotion, Residency},
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::Arc};

pub const CROWD: &str = "lab.windward.pedestrian";
const TAG: u64 = 0x4352_0000;
const STRIDE_FRAMES: usize = 24;
const ROLES: [&str; 4] = [
    "Dockhand",
    "Market porter",
    "Ferry passenger",
    "Coastal courier",
];
const CLOTH: [[[u8; 3]; 8]; 4] = [
    [
        [39, 55, 65],
        [164, 72, 43],
        [234, 185, 72],
        [150, 99, 75],
        [58, 45, 37],
        [228, 204, 140],
        [65, 77, 71],
        [143, 145, 150],
    ],
    [
        [50, 43, 44],
        [40, 105, 104],
        [148, 65, 54],
        [178, 126, 100],
        [84, 56, 38],
        [157, 175, 161],
        [43, 58, 70],
        [178, 150, 108],
    ],
    [
        [54, 68, 80],
        [184, 148, 101],
        [74, 57, 54],
        [188, 151, 117],
        [90, 57, 41],
        [193, 158, 116],
        [78, 69, 62],
        [112, 133, 132],
    ],
    [
        [56, 58, 60],
        [67, 84, 143],
        [54, 62, 82],
        [118, 80, 65],
        [90, 67, 48],
        [119, 145, 178],
        [58, 77, 90],
        [146, 152, 133],
    ],
];

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    residents_per_cell: u32,
    lane_centres_m: [f32; 4],
    speed_range_m_s: [f32; 2],
    patrol_half_span_m: f32,
}
impl Settings {
    pub(super) fn validate(&self) -> Result<()> {
        let [lo, hi] = self.speed_range_m_s;
        ensure!(
            self.residents_per_cell <= 32
                && self
                    .lane_centres_m
                    .iter()
                    .all(|&z| (1.5..30.5).contains(&z))
                && hi.is_finite()
                && lo > 0.
                && hi >= lo
                && (2.0..=64.).contains(&self.patrol_half_span_m),
            "invalid Windward pedestrian configuration"
        );
        Ok(())
    }
}

pub(crate) const TAG_RANGE: [Id; 2] = [TAG, TAG + (ROLES.len() * STRIDE_FRAMES) as u64];
pub fn is_crowd_mesh(tag: Id) -> bool {
    (TAG_RANGE[0]..TAG_RANGE[1]).contains(&tag)
}
pub(crate) fn register_proxy_motion(w: &mut World) {
    w.register_proxy_motion(ProxyMotion {
        key: CROWD,
        accepts: is_crowd_mesh,
        sample: distant_walk,
    });
}

fn distant_walk(p: &mut Proxy, seconds: f64, beyond: f32) {
    // Each dormant person strolls independently around their last solved (or authored) position.
    // Blend in body space so entering the interaction radius restores the exact same pose.
    let seed = mix(p.id as u32);
    let unit = |v: u32| (v & 255) as f32 / 255.;
    let smooth = |v: f32| {
        let s = v.clamp(0., 1.);
        s * s * (3. - 2. * s)
    };
    let blend = smooth(beyond / (16. + 12. * unit(seed)));
    let period = 13. + 10. * f64::from(unit(seed >> 8));
    let t =
        ((seconds / period + f64::from(unit(seed >> 16))).fract() * std::f64::consts::TAU) as f32;
    let radius = 2.0 + 2.5 * unit(seed >> 8);
    let x = radius * t.sin() * blend;
    let yaw = std::f32::consts::PI * smooth((0.25 - t.cos()) / 0.5) * blend;
    p.model *= Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), Vec3::X * x);
    let which = (p.mesh - TAG) as usize;
    let rest_phase = (which % STRIDE_FRAMES) as f32 / STRIDE_FRAMES as f32;
    // A complete out-and-back travels four radii. Integrating |cos| locks the feet to
    // path distance even at the turning points; both counterpart phases have the same joints.
    let path_fraction = if t < std::f32::consts::FRAC_PI_2 {
        t.sin()
    } else if t < 1.5 * std::f32::consts::PI {
        2. - t.sin()
    } else {
        4. + t.sin()
    };
    let cycles = (seconds / period + f64::from(unit(seed >> 16))).floor();
    let travel = f64::from(radius) * (4. * cycles + f64::from(path_fraction));
    let gait = ((travel / 1.40 + f64::from(rest_phase)) * std::f64::consts::TAU).sin() as f32;
    let rest = (rest_phase * std::f32::consts::TAU).sin();
    let sin = rest + (gait - rest) * blend;
    let a = sin.clamp(-1., 1.).asin() / std::f32::consts::TAU;
    // Preserve the rest branch of asin: phases with the same sine share the baked pose.
    let phase = if (0.25..=0.75).contains(&rest_phase) {
        0.5 - a
    } else {
        a.rem_euclid(1.)
    };
    p.mesh = tag(which / STRIDE_FRAMES, phase);
}
fn tag(role: usize, phase: f32) -> Id {
    let pose = (phase * STRIDE_FRAMES as f32).round() as usize % STRIDE_FRAMES;
    TAG + (role * STRIDE_FRAMES + pose) as u64
}

pub(crate) fn build_assets(
    world: &mut World,
    bindings: &mut Vec<RegionClusterBinding>,
) -> BTreeSet<Id> {
    let sphere = primitives::sphere(8, 6);
    let mut meshes = BTreeSet::new();
    let materials =
        std::array::from_fn::<_, 4, _>(|i| worker_rig::uniform(world, ROLES[i], CLOTH[i]));
    for silhouette in 0..2 {
        let bind = worker_rig::workwear_mesh(&sphere, silhouette == 1);
        for pose in 0..STRIDE_FRAMES {
            let phase = pose as f32 / STRIDE_FRAMES as f32;
            let mesh = world.spawn(Entity {
                name: format!("Harbour workwear {silhouette}, stride {pose}"),
                mesh: Some(Arc::new(worker_rig::bake_stride(&bind, phase))),
                ..Default::default()
            });
            meshes.insert(mesh);
            for &role in &[2 * silhouette, 2 * silhouette + 1] {
                bindings.push(RegionClusterBinding::new(
                    tag(role, phase),
                    mesh,
                    materials[role],
                ));
            }
        }
    }
    meshes
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Walk {
    role: usize,
    direction: f32,
    speed_m_s: f32,
    stride_m: f32,
    limit_m: f32,
    travelled: f32,
    phase: f32,
}
impl Walk {
    fn intent(self) -> PlanarIntent {
        PlanarIntent {
            velocity: Vec2::X * (self.direction * self.speed_m_s),
            facing: Quat::from_rotation_y(if self.direction > 0. {
                0.
            } else {
                std::f32::consts::PI
            }),
        }
    }
}

/// Stateless placement noise keeps identities and appearance independent of page request order.
fn mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846ca68b);
    v ^ (v >> 16)
}

/// Number of walker templates appended by [`push_prototypes`].
pub(crate) const VARIANTS: u32 = 32;

/// Heading of a template: even groups of four walk toward +X, odd groups toward -X.
pub(crate) fn variant_yaw(variant: u32) -> f32 {
    if (variant / 4).is_multiple_of(2) {
        0.
    } else {
        std::f32::consts::PI
    }
}

/// Append [`VARIANTS`] interactive walker templates covering gait phase, speed, occupation and
/// direction. Returns the index of the first template.
pub(crate) fn push_prototypes(
    prototypes: &mut Vec<Prototype>,
    speed_range_m_s: [f32; 2],
    patrol_half_span_m: f32,
) -> Result<u32> {
    let base = u32::try_from(prototypes.len())?;
    for variant in 0..VARIANTS as usize {
        let role = variant % ROLES.len();
        let phase = ((variant * 7) % STRIDE_FRAMES) as f32 / STRIDE_FRAMES as f32;
        let speed_fraction = ((variant * 13) % 32) as f32 / 31.;
        let [low, high] = speed_range_m_s;
        let walk = Walk {
            role,
            phase,
            direction: if variant_yaw(variant as u32) == 0. {
                1.
            } else {
                -1.
            },
            speed_m_s: low + (high - low) * speed_fraction,
            stride_m: 1.22 + 0.28 * speed_fraction,
            limit_m: patrol_half_span_m * (0.6 + 0.4 * speed_fraction),
            travelled: 0.,
        };
        let mesh = tag(role, phase);
        prototypes.push(Prototype {
            mesh,
            interactive: true,
            entity: Entity {
                name: ROLES[role].into(),
                components: [
                    (PLANAR_INTENT.into(), serde_json::to_value(walk.intent())?),
                    (CROWD.into(), serde_json::to_value(walk)?),
                    (PROXY_MESH.into(), mesh.into()),
                    (
                        CHARACTER_BODY.into(),
                        serde_json::to_value(CharacterBody::new(Vec3::ZERO))?,
                    ),
                    (
                        crate::scene::MOTION_POLICY.into(),
                        serde_json::to_value(MotionPolicy::DYNAMIC)?,
                    ),
                ]
                .into(),
                ..Default::default()
            },
        });
    }
    Ok(base)
}

pub(super) fn append(
    prototypes: &mut Vec<Prototype>,
    rows: &mut Vec<Placement>,
    coarse: &mut [CellParts],
    origin: [i64; 2],
    length: u32,
    settings: Settings,
) -> Result<()> {
    if settings.residents_per_cell == 0 {
        return Ok(());
    }
    let base = push_prototypes(
        prototypes,
        settings.speed_range_m_s,
        settings.patrol_half_span_m,
    )?;
    for x in 0..length {
        for n in 0..settings.residents_per_cell {
            let h = mix(x.wrapping_mul(61) + n);
            let variant = (h >> 16) % VARIANTS;
            let proto = base + variant;
            let off = |v: u32| ((v & 255) as f32 + 0.5) / 256.;
            let fraction = (n as f32 + 0.15 + 0.7 * off(h)) / settings.residents_per_cell as f32;
            let lane = settings.lane_centres_m[((n + x) % 4) as usize];
            let mut world_x = (x as f32 + fraction) * 32.;
            let route_margin = settings.patrol_half_span_m + 1.;
            if world_x < route_margin || world_x > length as f32 * 32. - route_margin {
                // Leave room to walk back and forth without stepping beyond the authored deck.
                world_x = if x < length / 2 {
                    world_x + route_margin
                } else {
                    world_x - route_margin
                };
            }
            let cell_x = (world_x / 32.).floor() as i64;
            let position = Vec3::new(
                world_x - cell_x as f32 * 32.,
                0.,
                lane + (off(h >> 8) - 0.5) * 1.65,
            );
            let yaw = variant_yaw(variant);
            let scale = 0.92 + off(h >> 20) * 0.16;
            let local = Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(yaw),
                position,
            );
            let key = 1_100_000_000 + u64::from(x) * 32 + u64::from(n);
            place(
                rows,
                coarse,
                [origin[0] + cell_x, origin[1]],
                key,
                proto,
                prototypes[proto as usize].mesh,
                local,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn install(schedule: &mut Schedule) -> Result<()> {
    schedule.add_fixed_system(
        crate::movement::character::control::clock(),
        Arc::new(Pedestrians),
    )
}
struct Pedestrians;
impl SimulationSystem for Pedestrians {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(CROWD),
            after: &[CHARACTER_BODY],
        }
    }
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Resolve coastal pedestrian stride",
            reads: &[Component(CROWD), Component(RESOLVED)],
            writes: &[
                Component(CROWD),
                Component(PROXY_MESH),
                Component(PLANAR_INTENT),
            ],
        }
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        for &id in cx.component_owners(CROWD)? {
            if !cx.region_contact_ready(id) {
                continue;
            }
            let mut walk = *cx
                .component::<Walk>(id, CROWD)?
                .context("missing pedestrian patrol")?;
            let solved = cx
                .component::<ResolvedMotion>(id, RESOLVED)?
                .context("missing pedestrian solution")?;
            let dx = solved.velocity.x * dt;
            let prior = tag(walk.role, walk.phase);
            walk.travelled += dx;
            walk.phase = (walk.phase + dx.abs() / walk.stride_m).fract();
            let next = tag(walk.role, walk.phase);
            if next != prior {
                cx.set_bound_state(id, PROXY_MESH, next)?;
            }
            if walk.travelled * walk.direction >= walk.limit_m {
                walk.direction = -walk.direction;
                cx.set_bound_state(id, PLANAR_INTENT, walk.intent())?;
            }
            cx.set_bound_state(id, CROWD, walk)?;
        }
        Ok(())
    }
}

#[derive(Default, Serialize)]
pub struct Census {
    pub active: usize,
    pub represented: usize,
    /// Projected body centres in the camera frustum; occlusion needs a depth/pixel test.
    pub in_frustum: usize,
    pub walking_in_frustum: usize,
}
pub fn census(world: &World, residency: &Residency, camera: Camera, extent: [u32; 2]) -> Census {
    let mut out = Census {
        active: world.entities.component_owners(CROWD).len(),
        ..Default::default()
    };
    let m = camera.view_projection(extent);
    let eye = camera.eye();
    let radius = world
        .regions
        .as_ref()
        .map_or(0., |index| index.visual_radius);
    for block in residency.proxies().iter() {
        for p in block
            .in_frame(world.region_origin)
            .filter(|p| is_crowd_mesh(p.mesh) && p.visible_from(eye, radius))
        {
            out.represented += 1;
            let h = m * p.model * Vec3::Y.extend(1.);
            if h.w > 0. && h.x.abs() <= h.w && h.y.abs() <= h.w && (0.0..=h.w).contains(&h.z) {
                out.in_frustum += 1;
                out.walking_in_frustum +=
                    usize::from(world.resolved_motion(p.id).ok().flatten().is_some_and(|m| {
                        world.region_contact_ready(p.id) && m.velocity.x.abs() > 0.1
                    }));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distant_gait_moves_without_a_physics_body_and_meets_the_near_pose() {
        let authored = Proxy {
            appearance: Default::default(),
            id: 5500137,
            mesh: tag(2, 0.375),
            model: Mat4::from_rotation_translation(
                Quat::from_rotation_y(1.8),
                Vec3::new(944., 0., 18.),
            ),
            interest_cell: None,
        };
        for seconds in [0., 7., 38., 20_000.] {
            let mut near = authored;
            distant_walk(&mut near, seconds, 0.);
            assert!(near == authored);
            let mut edge = authored;
            distant_walk(&mut edge, seconds, 0.01);
            assert!(edge.model.abs_diff_eq(authored.model, 1e-4));
            assert_eq!(edge.mesh, authored.mesh);
        }
        let mut first = authored;
        distant_walk(&mut first, 3., 100.);
        let mut later = authored;
        distant_walk(&mut later, 6., 100.);
        assert!((first.model.w_axis - later.model.w_axis).length() > 0.2);
        assert_eq!(first.id, later.id);
        assert_eq!((first.mesh - TAG) / STRIDE_FRAMES as u64, 2);
    }
    use crate::{
        experiments::assembly::SceneConfiguration,
        physics::{BoxCollider, COLLIDER},
        scene::regions::WorldIndex,
    };
    #[test]
    fn neighbours_walk_with_independent_stride_and_stable_render_identity() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let floor = Entity {
            components: [
                (
                    COLLIDER.into(),
                    serde_json::to_value(BoxCollider::default())?,
                ),
                (
                    crate::scene::MOTION_POLICY.into(),
                    serde_json::to_value(MotionPolicy::FIXED_COLLIDER)?,
                ),
            ]
            .into(),
            ..Default::default()
        };
        let mut prototypes = vec![Prototype {
            entity: floor,
            interactive: true,
            mesh: 1,
        }];
        let mut placements = Vec::new();
        let mut coarse = Vec::new();
        for x in 0..8 {
            let cell = [x, 0];
            let local = Mat4::from_scale_rotation_translation(
                Vec3::new(32., 1., 32.),
                Quat::IDENTITY,
                Vec3::new(16., -0.5, 16.),
            );
            placements.push(Placement::in_cell(x as u64, 0, cell, local));
            coarse.push((cell, vec![(1, local, Some(x as u64))]));
        }
        append(
            &mut prototypes,
            &mut placements,
            &mut coarse,
            [0, 0],
            8,
            Settings {
                residents_per_cell: 4,
                lane_centres_m: [3., 5., 18.5, 21.3],
                speed_range_m_s: [0.9, 1.6],
                patrol_half_span_m: 18.,
            },
        )?;
        let mut index = WorldIndex::cook(temp.path(), prototypes, placements)?;
        index.visual_radius = 160.;
        for (cell, parts) in coarse {
            index.set_cell_proxies_identified(cell, parts)?;
        }
        let mut world = World::default();
        world.regions = Some(Arc::new(index));
        register_proxy_motion(&mut world);
        let mut w = Arc::new(world);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut cfg = SceneConfiguration::prepare(&w, &pool, Default::default())?;
        install(&mut cfg.schedule)?;
        let mut rt = Residency::open(&w)?.unwrap();
        let mut poses = std::collections::BTreeMap::<Id, BTreeSet<Id>>::new();
        let mut initial = std::collections::BTreeMap::<Id, Vec3>::new();
        let mut walkers = BTreeSet::new();
        // Start the gait measurement once the worker has delivered the actors and their floors.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            rt.advance_drivers(
                Arc::make_mut(&mut w),
                &[Vec3::new(128., 2., 12.)],
                &cfg.movement,
                0.,
            )?;
            if w.active_region_actors().count() >= 12
                && rt.counts().pending == 0
                && w.active_region_actors()
                    .filter(|&id| w.region_contact_ready(id))
                    .count()
                    >= 12
            {
                break;
            }
            ensure!(
                std::time::Instant::now() < until,
                "crowd contact pages did not become ready: {:?}, {} live actors",
                rt.counts(),
                w.active_region_actors().count()
            );
            std::thread::yield_now();
        }
        for _ in 0..125 {
            rt.advance_drivers(
                Arc::make_mut(&mut w),
                &[Vec3::new(128., 2., 12.)],
                &cfg.movement,
                1. / 30.,
            )?;
            cfg.schedule.tick(&mut w, 1. / 30., &pool)?;
            rt.complete_actor_step(Arc::make_mut(&mut w));
            let mut ids = BTreeSet::new();
            for block in rt.proxies().iter() {
                for p in block
                    .in_frame(w.region_origin)
                    .filter(|p| is_crowd_mesh(p.mesh))
                {
                    assert!(ids.insert(p.id), "resident and proxy are both visible");
                    poses.entry(p.id).or_default().insert(p.mesh);
                    let position = p.model.w_axis.truncate();
                    let start = initial.entry(p.id).or_insert(position);
                    if (position.x - start.x).abs() > 1.
                        && w.resolved_motion(p.id)?
                            .is_some_and(|r| r.support.is_some())
                    {
                        walkers.insert(p.id);
                    }
                }
            }
            std::thread::yield_now();
        }
        ensure!(
            walkers.len() >= 12,
            "only {} residents walked with support",
            walkers.len()
        );
        ensure!(
            walkers.iter().all(|id| poses[id].len() >= 8),
            "missing articulated gait frames"
        );
        Ok(())
    }
}
