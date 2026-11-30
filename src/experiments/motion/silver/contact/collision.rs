//! Character-clock collision snapshot backed by `crate::physics::world::CollisionWorld`.
use super::*;
use crate::{
    engine::SimulationData::{Component, LocalTransformsById, Resource as SimResource},
    physics::{CHARACTER_COLLISION, CollisionPublisherSpec, TURNTABLE, world::register_bound},
};

pub(super) fn register(w: &World, schedule: &mut Schedule) -> Result<()> {
    register_bound(
        w,
        schedule,
        CollisionPublisherSpec {
            domain: character_clock(),
            resource_key: CHARACTER_COLLISION,
            actor_component: SETTING,
            after: &[TURNTABLE],
            reads: &[
                LocalTransformsById,
                Component(MOTION_POLICY),
                Component(TURNTABLE),
                SimResource(CHARACTER_COLLISION),
            ],
            writes: &[SimResource(CHARACTER_COLLISION)],
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::TickRate,
        movement::character::{RESOLVED, ResolvedMotion},
        physics::{BoxCollider, Capsule, collision::Bounds},
        scene::Entity,
    };

    #[test]
    fn rebinding_keeps_swept_colliders_and_resets_reused_or_reparented_samples() -> Result<()> {
        let mut w = World::default();
        let frame = w.spawn(Entity::default());
        let other_frame = w.spawn(Entity::default());
        let actor = w.spawn(Entity {
            parent: Some(frame),
            ..Default::default()
        });
        w.set_setting(actor, SETTING, serde_json::json!({}));
        let late_shape = w.spawn(Entity {
            local: Mat4::from_translation(Vec3::X * 100.),
            ..Default::default()
        });
        let wall = w.spawn(Entity {
            local: Mat4::from_translation(Vec3::X * (-2.)),
            ..Default::default()
        });
        w.set_box_collider(wall, BoxCollider::default())?;
        let mut schedule = Schedule::default();
        schedule.add_fixed_system(character_clock(), Arc::new(crate::physics::Turntables))?;
        register(&w, &mut schedule)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let mut w = Arc::new(w);
        let tick = |s: &mut Schedule, w: &mut Arc<World>| s.tick(w, 1. / 60., &pool);
        tick(&mut schedule, &mut w)?;
        // A new earlier-ID shape shifts the old wall's index. The wall crosses the stationary actor.
        let edit = Arc::make_mut(&mut w);
        edit.set_box_collider(late_shape, BoxCollider::default())?;
        edit.set_local(wall, Mat4::from_translation(Vec3::X * 2.))?;
        edit.set_local(frame, Mat4::from_translation(Vec3::Z * 0.05))?;
        tick(&mut schedule, &mut w)?;
        let query = w.simulation_resources[CHARACTER_COLLISION]
            .downcast_ref::<crate::physics::CollisionWorld>()
            .unwrap();
        let area = Bounds {
            lo: Vec3::splat(-0.2),
            hi: Vec3::splat(0.2),
        };
        let set = query.near(actor, Capsule::default(), area);
        let crossing = set
            .iter()
            .find(|c| c.id == wall)
            .context("wall lost from swept BVH")?;
        let previous = crossing
            .previous
            .context("wall starts cold after unrelated binding edit")?;
        assert!(
            previous
                .w_axis
                .truncate()
                .abs_diff_eq(Vec3::X * (-2.), 1e-6)
        );
        assert!((crossing.transform.w_axis.x - 2.).abs() < 1e-6);
        let collider_index = |q: &crate::physics::CollisionWorld, id| {
            q.binding.boxes.binary_search_by_key(&id, |b| b.id).unwrap()
        };
        assert!(
            query
                .previous
                .placement(collider_index(query, late_shape))
                .is_none()
        );
        // The swept region expires once the wall has spent a full step at rest.
        tick(&mut schedule, &mut w)?;
        let query = w.simulation_resources[CHARACTER_COLLISION]
            .downcast_ref::<crate::physics::CollisionWorld>()
            .unwrap();
        assert!(
            query
                .near(actor, Capsule::default(), area)
                .iter()
                .all(|c| c.id != wall)
        );
        let still = w.simulation_resources[CHARACTER_COLLISION].clone();
        tick(&mut schedule, &mut w)?;
        assert!(Arc::ptr_eq(
            &still,
            &w.simulation_resources[CHARACTER_COLLISION]
        ));
        let edit = Arc::make_mut(&mut w);
        edit.entities.get_mut(&actor).unwrap().parent = Some(other_frame);
        edit.entities.remove(&wall);
        let new_wall = edit.spawn(Entity::default());
        assert_eq!(new_wall, wall);
        edit.set_box_collider(new_wall, BoxCollider::default())?;
        tick(&mut schedule, &mut w)?;
        let query = w.simulation_resources[CHARACTER_COLLISION]
            .downcast_ref::<crate::physics::CollisionWorld>()
            .unwrap();
        assert!(
            query
                .previous
                .placement(collider_index(query, new_wall))
                .is_none()
        );
        assert!(
            query
                .previous
                .parent(actor, query.binding.parents[&actor].unwrap())
                .is_none()
        );
        assert!(
            query
                .previous
                .placement(collider_index(query, late_shape))
                .is_some()
        );
        // Nothing samples geometry while every character is detached.
        Arc::make_mut(&mut w).remove_typed_component(actor, SETTING);
        for x in [1., 2., 3.] {
            Arc::make_mut(&mut w).set_local(new_wall, Mat4::from_translation(Vec3::X * x))?;
            tick(&mut schedule, &mut w)?;
        }
        Arc::make_mut(&mut w).set_setting(actor, SETTING, serde_json::json!({}));
        tick(&mut schedule, &mut w)?;
        let query = w.simulation_resources[CHARACTER_COLLISION]
            .downcast_ref::<crate::physics::CollisionWorld>()
            .unwrap();
        assert!(
            query
                .previous
                .placement(collider_index(query, new_wall))
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn character_discovers_unbound_solids_on_a_different_parent_and_keeps_its_layer_mask()
    -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        for hz in [30, 60, 120] {
            let mut world = scene()?;
            let actor = super::super::actor(&world).unwrap();
            let at = Vec3::new(8., 0.9, 0.);
            let mut c = world
                .typed_component::<Contact>(actor, SETTING)?
                .unwrap()
                .into_owned();
            let plate = c.plate.unwrap();
            c.auto_walk = false;
            c.play = None;
            world.set_typed_component(actor, SETTING, c);
            world.set_local(actor, Mat4::from_translation(at))?;
            let mut body = dynamics::Body::new(at);
            body.capsule.mask = 1;
            body.particle.momentum = Vec3::new(4., 6., 0.) * body.particle.mass;
            let cap = body.capsule;
            world.set_typed_component(actor, dynamics::BODY, body);
            let parent = world.spawn(Entity {
                local: Mat4::from_translation(Vec3::X * 8.),
                ..Default::default()
            });
            let shape = |w: &mut World, at, extents, layers| -> Result<Id> {
                let id = w.spawn(Entity {
                    parent: Some(parent),
                    local: Mat4::from_translation(at),
                    ..Default::default()
                });
                w.set_box_collider(
                    id,
                    BoxCollider {
                        half_extents: extents,
                        layers,
                        ..Default::default()
                    },
                )?;
                Ok(id)
            };
            let floor = shape(&mut world, Vec3::new(0., 0., 0.), Vec3::new(2., 0.1, 2.), 1)?;
            shape(
                &mut world,
                Vec3::new(0.8, 1.5, 0.),
                Vec3::new(0.04, 1.5, 2.),
                1,
            )?;
            shape(
                &mut world,
                Vec3::new(0., 2.6, 0.),
                Vec3::new(2., 0.1, 2.),
                1,
            )?;
            shape(
                &mut world,
                Vec3::new(0.25, 1.5, 0.),
                Vec3::new(0.04, 1.5, 2.),
                2,
            )?;
            let barrier = world.spawn(Entity {
                local: Mat4::from_translation(Vec3::new(8., 1.5, 2.)),
                ..Default::default()
            });
            world.set_box_collider(
                barrier,
                BoxCollider {
                    half_extents: Vec3::new(2., 1.5, 0.04),
                    ..Default::default()
                },
            )?;
            let mut schedule = Schedule::default();
            install(&world, &mut schedule)?;
            schedule.set_tick_rate(character_clock().name, TickRate::Hertz(hz))?;
            let mut w = Arc::new(world);
            let initial = w.clone();
            let mut hit = [false; 2];
            let mut farthest = at.x;
            for _ in 0..hz {
                schedule.tick(&mut w, 1. / hz as f32, &pool)?;
                let solved = w
                    .typed_component::<ResolvedMotion>(actor, RESOLVED)?
                    .unwrap();
                let pos = solved.root_local.w_axis.truncate();
                farthest = farthest.max(pos.x);
                assert!(
                    pos.x + cap.radius <= 8.761 && pos.y + cap.height <= 2.501,
                    "tunneled at {hz} Hz: {pos:?}"
                );
                if let Some(n) = solved.blocking_normal {
                    hit[0] |= n.x < -0.9;
                    hit[1] |= n.y < -0.9;
                }
            }
            assert!(
                hit.into_iter().all(|v| v) && farthest > 8.50,
                "missing contact at {hz}Hz {hit:?}, {farthest}"
            );
            assert_eq!(
                w.typed_component::<ResolvedMotion>(actor, RESOLVED)?
                    .unwrap()
                    .support,
                Some(floor)
            );
            let before = initial
                .typed_component::<crate::physics::Spring>(plate, crate::physics::SPRING)?
                .unwrap();
            let after = w
                .typed_component::<crate::physics::Spring>(plate, crate::physics::SPRING)?
                .unwrap();
            assert!(
                std::ptr::eq(before.as_ref(), after.as_ref()),
                "an untouched plate was committed again"
            );
            // Moving the collider's parent moves the surface in the character's reference frame.
            let old = w.entities[&actor].local.w_axis.truncate();
            Arc::make_mut(&mut w)
                .set_local(parent, Mat4::from_translation(Vec3::new(8., 0., 0.01)))?;
            schedule.tick(&mut w, 1. / hz as f32, &pool)?;
            let moved = w.entities[&actor].local.w_axis.truncate();
            assert!((moved.z - old.z - 0.01).abs() < 1e-3);
            // A carrier impulse exceeds the original world query. A stationary thin wall still blocks it.
            Arc::make_mut(&mut w)
                .set_local(parent, Mat4::from_translation(Vec3::new(8., 0., 4.)))?;
            schedule.tick(&mut w, 1. / hz as f32, &pool)?;
            let clipped = w.entities[&actor].local.w_axis.z;
            assert!(
                (1.76..1.79).contains(&clipped),
                "missed wall outside initial support query at {hz}Hz: {clipped}"
            );
        }
        Ok(())
    }
}
