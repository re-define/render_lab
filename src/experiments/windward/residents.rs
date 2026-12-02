//! Region-owned causeway worker and cargo. The root and AI clock live in the region
//! overlay, while the shared render assets and an invisible skin palette remain resident.
#[path = "cargo.rs"]
mod cargo;
#[path = "crowd.rs"]
mod crowd;
pub(super) fn register_proxy_motion(w: &mut World) {
    crowd::register_proxy_motion(w);
}
pub use crowd::{CROWD, census, is_crowd_mesh};
#[path = "worker_rig.rs"]
mod worker_rig;
use crate::movement::character::control::{PLANAR_INTENT, PlanarIntent};
use crate::{
    engine::{
        Schedule,
        SimulationData::{Component, LocalTransformsById},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
    movement::{
        character::{CHARACTER_BODY, CharacterBody, RESOLVED, ResolvedMotion},
        linear::{LINEAR_BODY, LinearBody},
    },
    physics::{ANGULAR_BODY, AngularBody, BoxCollider, COLLIDER},
    render::clusters::{self, RegionClusterBinding},
    scene::{
        Entity, Id, Instance, MotionPolicy, World,
        regions::{Placement, Prototype},
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const PATROL: &str = "lab.windward.patrol";
pub const CARGO: &str = "lab.windward.cargo";
const WORKER_TAG: u64 = 0x574B0001;
const CARGO_TAG: u64 = 0x574B0002;

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Tuning {
    inspector_start_m: [f32; 3],
    patrol_bounds_m: [f32; 2],
    walk_speed_m_s: f32,
    stride_m: f32,
    cargo_start_m: [f32; 3],
    cargo_mass_kg: f32,
    crowd: crowd::Settings,
}
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Patrol {
    tuning: Tuning,
    travelled: f32,
    direction: f32,
    phase: f32,
    palette: Id,
}

#[derive(Serialize)]
pub(super) struct Residents {
    worker: Entity,
    cargo: Entity,
    tuning: Tuning,
}

pub(super) fn build(w: &mut World) -> Result<Residents> {
    register_proxy_motion(w);
    let tuning: Tuning = crate::config::module(
        "windward-residents.json",
        include_str!("../../../config/windward-residents.json"),
    )?;
    ensure!(
        tuning.walk_speed_m_s > 0.
            && tuning.stride_m > 0.
            && tuning.cargo_mass_kg > 0.
            && tuning.patrol_bounds_m[0] < 0.
            && tuning.patrol_bounds_m[1] > 0.
            && Vec3::from(tuning.inspector_start_m).is_finite()
            && Vec3::from(tuning.cargo_start_m).is_finite(),
        "invalid causeway residents configuration"
    );
    tuning.crowd.validate()?;
    let rig = worker_rig::build(w)?;
    let (crate_mesh, crate_material) = cargo::build(w);
    let (binding_settings, raw_bindings) = w
        .first_raw_component(clusters::REGION_BINDINGS_SETTING)
        .context("missing causeway mesh bindings")?;
    let mut bindings: Vec<RegionClusterBinding> = serde_json::from_value(raw_bindings.clone())?;
    w.set_typed_component(
        binding_settings,
        clusters::COUNTED_REGION_TAGS,
        crowd::TAG_RANGE,
    );
    bindings.extend([
        RegionClusterBinding {
            tag: WORKER_TAG,
            mesh: rig.rest_mesh,
            material: rig.material,
        },
        RegionClusterBinding {
            tag: CARGO_TAG,
            mesh: crate_mesh,
            material: crate_material,
        },
    ]);
    let crowd_meshes = crowd::build_assets(w, &mut bindings);
    clusters::set_region_bindings(w, &bindings)?;
    clusters::prepare_selected(w, |id, _| {
        id == rig.rest_mesh || id == crate_mesh || crowd_meshes.contains(&id)
    })?;
    let patrol = Patrol {
        tuning,
        travelled: 0.,
        direction: 1.,
        phase: 0.,
        palette: rig.skin,
    };
    let worker = Entity {
        name: "Tideway inspector".into(),
        instance: Some(Instance::new(rig.mesh, Some(rig.material))),
        skin_binding: Some(rig.skin),
        components: [
            (
                PLANAR_INTENT.into(),
                serde_json::to_value(PlanarIntent {
                    velocity: glam::Vec2::X * tuning.walk_speed_m_s,
                    facing: Quat::IDENTITY,
                })?,
            ),
            (PATROL.into(), serde_json::to_value(patrol)?),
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
    };
    let cargo = Entity {
        name: "Dock freight crate".into(),
        instance: Some(Instance::new(crate_mesh, Some(crate_material))),
        components: [
            (CARGO.into(), true.into()),
            (
                COLLIDER.into(),
                serde_json::to_value(BoxCollider::default())?,
            ),
            (
                LINEAR_BODY.into(),
                serde_json::to_value(LinearBody {
                    mass: tuning.cargo_mass_kg,
                    ..Default::default()
                })?,
            ),
            (
                ANGULAR_BODY.into(),
                serde_json::to_value(AngularBody {
                    inertia: Vec3::splat(tuning.cargo_mass_kg / 6.),
                    momentum: Vec3::ZERO,
                    torque: Vec3::ZERO,
                })?,
            ),
            (
                crate::scene::MOTION_POLICY.into(),
                serde_json::to_value(MotionPolicy::DYNAMIC)?,
            ),
        ]
        .into(),
        ..Default::default()
    };
    Ok(Residents {
        worker,
        cargo,
        tuning,
    })
}

pub(super) fn append(
    prototypes: &mut Vec<Prototype>,
    rows: &mut Vec<Placement>,
    coarse: &mut [CellParts],
    origin: [i64; 2],
    length_cells: u32,
    res: &Residents,
) -> Result<()> {
    for (i, (entity, tag, start)) in [
        (&res.worker, WORKER_TAG, res.tuning.inspector_start_m),
        (&res.cargo, CARGO_TAG, res.tuning.cargo_start_m),
    ]
    .into_iter()
    .enumerate()
    {
        let index = u32::try_from(prototypes.len())?;
        prototypes.push(Prototype {
            entity: entity.clone(),
            interactive: true,
            mesh: tag,
        });
        let pos = Vec3::from(start);
        let offset = [(pos.x / 32.).floor() as i64, (pos.z / 32.).floor() as i64];
        let local = pos - Vec3::new(offset[0] as f32 * 32., 0., offset[1] as f32 * 32.);
        let key = 1_000_000_010 + i as u64;
        let cell = [origin[0] + offset[0], origin[1] + offset[1]];
        let model = Mat4::from_translation(local);
        place(rows, coarse, cell, key, index, tag, model)?;
    }
    crowd::append(
        prototypes,
        rows,
        coarse,
        origin,
        length_cells,
        res.tuning.crowd,
    )
}

pub(super) type CellParts = ([i64; 2], Vec<(Id, Mat4, Option<u64>)>);
fn place(
    rows: &mut Vec<Placement>,
    coarse: &mut [CellParts],
    cell: [i64; 2],
    key: u64,
    prototype: u32,
    tag: Id,
    local: Mat4,
) -> Result<()> {
    let i = coarse
        .binary_search_by_key(&cell, |(c, _)| *c)
        .map_err(|_| anyhow::anyhow!("resident lies outside the authored coast at {cell:?}"))?;
    rows.push(Placement::in_cell(key, prototype, cell, local));
    coarse[i].1.push((tag, local, Some(key)));
    Ok(())
}
pub(super) fn install(schedule: &mut Schedule) -> Result<()> {
    schedule.add_fixed_system(crate::movement::character::control::clock(), Arc::new(Pose))?;
    crowd::install(schedule)
}

struct Pose;
impl SimulationSystem for Pose {
    fn order(&self) -> SystemOrder {
        SystemOrder {
            key: Some("lab.windward.patrol.pose"),
            after: &[CHARACTER_BODY],
        }
    }
    fn access(&self) -> SystemAccess {
        SystemAccess {
            name: "Causeway worker gait",
            reads: &[
                Component(PATROL),
                Component(RESOLVED),
                Component(worker_rig::RIG),
                LocalTransformsById,
            ],
            writes: &[
                Component(PATROL),
                Component(PLANAR_INTENT),
                LocalTransformsById,
            ],
        }
    }
    fn transform_targets(&self, b: &TransformBindings<'_>) -> Result<TransformTargets> {
        let reads = b.component_owners(PATROL)?.to_vec();
        let mut writes = vec![];
        for &rig in b.component_owners(worker_rig::RIG)? {
            writes.push(rig);
            let joints = b
                .world()
                .typed_component::<Vec<Id>>(rig, worker_rig::RIG)?
                .context("missing worker rig")?;
            writes.extend(joints.iter().copied());
        }
        Ok(TransformTargets { reads, writes })
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        for &id in cx.component_owners(PATROL)? {
            let mut p = *cx
                .component::<Patrol>(id, PATROL)?
                .context("missing patrol")?;
            let joints = cx
                .component::<Vec<Id>>(p.palette, worker_rig::RIG)?
                .context("missing worker bones")?;
            if !cx.region_contact_ready(id) {
                let root = cx.local(id)?.context("missing patrol transform")?;
                worker_rig::pose(cx, p.palette, &joints, root, p.phase, 0.)?;
                continue;
            }
            let Some(r) = cx.component::<ResolvedMotion>(id, RESOLVED)? else {
                let root = cx.local(id)?.context("missing patrol transform")?;
                worker_rig::pose(cx, p.palette, &joints, root, p.phase, 0.)?;
                continue;
            };
            let dx = r.velocity.x * dt;
            p.travelled += dx;
            if p.travelled >= p.tuning.patrol_bounds_m[1] {
                p.direction = -1.;
            } else if p.travelled <= p.tuning.patrol_bounds_m[0] {
                p.direction = 1.;
            }
            p.phase = (p.phase + dx.abs() / p.tuning.stride_m).fract();
            let joints = cx
                .component::<Vec<Id>>(p.palette, worker_rig::RIG)?
                .context("missing worker bones")?;
            worker_rig::pose(
                cx,
                p.palette,
                &joints,
                r.root_local,
                p.phase,
                (r.velocity.x.abs() / p.tuning.walk_speed_m_s).min(1.),
            )?;
            let yaw = if p.direction > 0. {
                0.
            } else {
                std::f32::consts::PI
            };
            cx.set_bound_state(
                id,
                PLANAR_INTENT,
                PlanarIntent {
                    velocity: glam::Vec2::X * (p.direction * p.tuning.walk_speed_m_s),
                    facing: Quat::from_rotation_y(yaw),
                },
            )?;
            cx.set_bound_state(id, PATROL, p)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{experiments::assembly::SceneConfiguration, scene::regions::Residency};

    #[test]
    fn inspector_crosses_sector_pushes_cargo_and_resumes_after_eviction() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg = serde_json::from_str(include_str!("../../../config/windward-reach.json"))?;
        let world = super::super::build(cfg, dir.path())?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
        let mut assembly = SceneConfiguration::prepare(&world, &pool, Default::default())?;
        let mut residency = Residency::open(&world)?.unwrap();
        let mut world = Arc::new(world);
        let dt = 1. / 60.;
        let tick = |world: &mut Arc<World>,
                    res: &mut Residency,
                    a: &mut SceneConfiguration,
                    view: Vec3|
         -> Result<()> {
            res.advance_drivers(Arc::make_mut(world), &[view], &a.movement, dt)?;
            a.schedule.tick(world, dt, &pool)?;
            res.complete_actor_step(Arc::make_mut(world));
            Ok(())
        };
        let close = Vec3::new(257., 2., 15.);
        let mut identity = None;
        let mut west = None;
        let mut east = None;
        let mut saw_crate = false;
        let mut returned = false;
        let mut peak = 0f32;
        let mut advanced_pose = false;
        for _ in 0..5000 {
            tick(&mut world, &mut residency, &mut assembly, close)?;
            let ids = world.entities.component_owners(PATROL);
            assert!(ids.len() <= 1, "duplicate resident after migration");
            if let Some(&actor) = ids.first() {
                assert_eq!(*identity.get_or_insert(actor), actor);
                let p = world.entities[&actor].local.w_axis;
                assert!(p.y > -0.04 && p.y < 0.2, "lost support at {p:?}");
                let state = world.typed_component::<Patrol>(actor, PATROL)?.unwrap();
                let joints = world
                    .typed_component::<Vec<Id>>(state.palette, worker_rig::RIG)?
                    .unwrap();
                advanced_pose |= world.entities[&joints[3]]
                    .local
                    .to_scale_rotation_translation()
                    .1
                    .z
                    .abs()
                    > 0.11;
                peak = peak.max(p.x);
                if world
                    .resolved_motion(actor)?
                    .is_some_and(|m| m.support.is_some())
                {
                    if p.x < 255. {
                        west = world.region_actor_cell(actor);
                    }
                    if p.x > 257. {
                        east = world.region_actor_cell(actor);
                    }
                }
                if let Some(&cargo) = world.entities.component_owners(CARGO).first() {
                    let actual =
                        crate::physics::collision::Bounds::for_box(world.entities[&cargo].local);
                    ensure!(
                        actual.lo.y >= -0.01,
                        "freight corner penetrated deck, y={}",
                        actual.lo.y
                    );
                    saw_crate |= world.linear_body(cargo)?.unwrap().momentum.x.abs() > 0.03;
                }
                if west.is_some()
                    && east.is_some()
                    && saw_crate
                    && advanced_pose
                    && p.x < 267.
                    && peak > 272.
                    && state.direction < 0.
                {
                    returned = true;
                    break;
                }
            }
            std::thread::yield_now();
        }
        ensure!(
            returned,
            "patrol incomplete: peak={peak} west={west:?} east={east:?} gait={advanced_pose} cargo={saw_crate}"
        );
        let actor = identity.unwrap();
        let from = west.unwrap();
        let to = east.unwrap();
        let index = world.regions.as_ref().unwrap();
        assert_ne!(index.sector_of(from), index.sector_of(to));
        let before = world.entities[&actor].local;
        let last_cell = world.region_actor_cell(actor);
        let phase = world
            .typed_component::<Patrol>(actor, PATROL)?
            .unwrap()
            .phase;
        for _ in 0..120 {
            tick(
                &mut world,
                &mut residency,
                &mut assembly,
                Vec3::new(1200., 0., 14.),
            )?;
            if !world.entities.contains_key(&actor) {
                break;
            }
        }
        assert!(!world.entities.contains_key(&actor));
        assert_eq!(world.region_actor_cell(actor), last_cell);
        assert!(!world.active_region_actors().any(|id| id == actor));
        let path = dir.path().join("tideway.scene.json");
        world.save(&path)?;
        let restored = World::load(&path)?;
        let mut assembly = SceneConfiguration::prepare(&restored, &pool, Default::default())?;
        let mut residency = Residency::open(&restored)?.unwrap();
        let mut restored = Arc::new(restored);
        for _ in 0..3000 {
            tick(&mut restored, &mut residency, &mut assembly, close)?;
            if restored.entities.contains_key(&actor) && restored.resolved_motion(actor)?.is_some()
            {
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(restored.entities.component_owners(PATROL), &[actor]);
        let after = restored.entities[&actor].local;
        assert!((after.w_axis - before.w_axis).length() < 0.15);
        let next = restored.typed_component::<Patrol>(actor, PATROL)?.unwrap();
        assert!(
            next.direction < 0. && ((next.phase - phase + 0.5).rem_euclid(1.) - 0.5).abs() < 0.10
        );
        Ok(())
    }
}
