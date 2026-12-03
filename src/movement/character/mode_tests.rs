use super::*;
use crate::{
    engine::{FixedDomain, Schedule},
    movement::linear::{self, LinearBody},
    physics::{AngularBody, BoxCollider, BoxSurface, SensorPhase, SensorTracker},
    scene::{Entity, MotionPolicy, World},
};
use std::time::Duration;

fn schedule(w: &World) -> Result<Schedule> {
    let mut s = Schedule::default();
    install(
        w,
        &mut s,
        CharacterPhysics::new(
            FixedDomain {
                name: "ladder-test",
                step: Duration::from_secs_f64(1. / 60.),
                max_steps: 4,
            },
            &[],
        ),
    )?;
    Ok(s)
}

#[test]
fn ladder_checkpoint_carries_velocity_and_sensor_history_across_workers() -> Result<()> {
    let mut w = World::default();
    let ladder = w.spawn(Entity::default());
    w.set_box_collider(
        ladder,
        BoxCollider {
            surface: BoxSurface::Anchor,
            ..Default::default()
        },
    )?;
    let sensor = w.spawn(Entity::default());
    w.set_box_collider(
        sensor,
        BoxCollider {
            surface: BoxSurface::Sensor,
            half_extents: Vec3::splat(1.),
            ..Default::default()
        },
    )?;
    let actor = w.spawn(Entity::default());
    let mut body = CharacterBody::new(Vec3::ZERO);
    body.settings.air_control = 0.;
    body.sensors = Some(SensorTracker::default());
    w.set_character_body(actor, body)?;
    w.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let four = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let tick = |w: &mut Arc<World>, s: &mut Schedule, pool: &rayon::ThreadPool, transition| {
        let id = actor;
        let mut p = ProposedMotion::next(
            w.resolved_motion(id)?.as_ref(),
            RootMotionRequest::new(w.entities[&id].local)?,
            None,
            None,
        )?;
        p.mode_change = transition;
        p.mode_velocity = Vec3::Y;
        Arc::make_mut(w).set_typed_component(id, PROPOSED, p);
        s.tick(w, 1. / 60., pool)?;
        Ok::<_, anyhow::Error>(w.character_body(actor)?.unwrap())
    };
    let mut s = schedule(&w)?;
    let mut w = Arc::new(w);
    let entered = tick(
        &mut w,
        &mut s,
        &one,
        Some(modes::ModeChange::Enter {
            key: modes::LADDER,
            attachment: Some(ladder),
            axis: Vec3::Y,
        }),
    )?;
    assert_eq!(
        entered.sensors.as_ref().unwrap().events[0].phase,
        SensorPhase::Enter
    );
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ladder.scene.json");
    w.save(&path)?;
    let mut loaded = Arc::new(World::load(&path)?);
    assert!(
        loaded
            .character_body(actor)?
            .unwrap()
            .sensors
            .unwrap()
            .events
            .is_empty()
    );
    let mut ss = schedule(&loaded)?;
    for (sim, clock, pool) in [(&mut w, &mut s, &one), (&mut loaded, &mut ss, &four)] {
        Arc::make_mut(sim).set_local(ladder, Mat4::from_translation(Vec3::X * 0.04))?;
        let moving = tick(sim, clock, pool, None)?;
        assert!(
            moving
                .particle
                .velocity()
                .abs_diff_eq(Vec3::new(2.4, 1., 0.), 1e-4)
        );
        assert_eq!(
            moving.sensors.as_ref().unwrap().events[0].phase,
            SensorPhase::Stay
        );
        Arc::make_mut(sim).set_local(sensor, Mat4::from_translation(Vec3::X * 20.))?;
        let released = tick(sim, clock, pool, Some(modes::ModeChange::Release))?;
        assert!(
            released.mode.is_none()
                && released.particle.velocity().x > 2.39
                && released.particle.velocity().y < 1.
        );
        assert_eq!(
            released.sensors.as_ref().unwrap().events[0].phase,
            SensorPhase::Exit
        );
    }
    assert_eq!(w.entities[&actor].local, loaded.entities[&actor].local);
    Ok(())
}

#[test]
fn eccentric_dynamic_boxes_exchange_equal_linear_and_nonzero_angular_impulses() -> Result<()> {
    let mut w = World::default();
    let mut ids = vec![];
    for (at, v) in [
        (Vec3::new(-0.51, 0.2, 0.), 3. * Vec3::X),
        (Vec3::new(0.51, -0.2, 0.), -3. * Vec3::X),
    ] {
        let id = w.spawn(Entity {
            local: Mat4::from_translation(at),
            ..Default::default()
        });
        w.set_motion_policy(id, MotionPolicy::DYNAMIC)?;
        w.set_box_collider(id, BoxCollider::default())?;
        w.set_linear_body(
            id,
            LinearBody {
                momentum: v,
                acceleration: Vec3::ZERO,
                ..Default::default()
            },
        )?;
        w.set_angular_body(
            id,
            AngularBody {
                inertia: Vec3::splat(1. / 6.),
                momentum: Vec3::ZERO,
                torque: Vec3::ZERO,
            },
        )?;
        ids.push(id);
    }
    let mut s = Schedule::default();
    linear::register(&mut s)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut w = Arc::new(w);
    s.tick(&mut w, 1. / 60., &pool)?;
    let a = w.linear_body(ids[0])?.unwrap().momentum;
    let b = w.linear_body(ids[1])?.unwrap().momentum;
    assert!(a.x < 2. && (a + b).length() < 1e-5);
    for id in ids {
        assert!(w.angular_body(id)?.unwrap().momentum.z.abs() > 1e-4);
    }
    Ok(())
}

#[test]
fn height_grid_queries_share_surface_slope_and_mask_with_character_landing() -> Result<()> {
    use crate::physics::{CHARACTER_COLLISION, Capsule, CollisionWorld, HeightField, QueryFilter};
    let mut w = World::default();
    let tile = w.spawn(Entity::default());
    w.set_heightfield(
        tile,
        HeightField {
            size: [2, 2],
            spacing: glam::Vec2::ONE,
            heights: vec![0., 0.5, 0., 0.5].into(),
            layers: 2,
        },
    )?;
    let p = Vec3::new(0.7, 1., 0.4);
    let actor = w.spawn(Entity {
        local: Mat4::from_translation(p),
        ..Default::default()
    });
    w.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
    w.set_character_body(actor, CharacterBody::new(p))?;
    let mut s = schedule(&w)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut w = Arc::new(w);
    for _ in 0..42 {
        let next = ProposedMotion::next(
            w.resolved_motion(actor)?.as_ref(),
            RootMotionRequest::new(w.entities[&actor].local)?,
            None,
            None,
        )?;
        Arc::make_mut(&mut w).set_typed_component(actor, PROPOSED, next);
        s.tick(&mut w, 1. / 60., &pool)?;
    }
    let solved = w.resolved_motion(actor)?.unwrap();
    assert_eq!(solved.support, Some(tile));
    let at = solved.root_local.w_axis.truncate();
    assert!((at.y - 0.5 * at.x).abs() < 0.002);
    let q = w.simulation_resources[CHARACTER_COLLISION]
        .downcast_ref::<CollisionWorld>()
        .unwrap();
    let a = Vec3::new(0.75, 2., 0.45);
    let b = a - 4. * Vec3::Y;
    let h = q.ray_cast(a, b, QueryFilter::default()).unwrap();
    assert_eq!(h.entity, tile);
    assert!(
        h.normal
            .abs_diff_eq(Vec3::new(-0.5, 1., 0.).normalize(), 1e-5)
            && (h.point.y - 0.375).abs() < 1e-4
    );
    assert!(
        q.ray_cast(
            a,
            b,
            QueryFilter {
                layers: 1,
                ..Default::default()
            }
        )
        .is_none()
    );
    let shape = Capsule {
        radius: 0.1,
        height: 0.6,
        mask: 2,
    };
    let cast = q.capsule_cast(shape, a, b, QueryFilter::default()).unwrap();
    assert_eq!(cast.entity, tile);
    assert!((cast.point.y - cast.point.x * 0.5).abs() < 0.0001);
    assert!(
        !q.overlap_capsule(shape, Vec3::new(0.75, 0.365, 0.45), QueryFilter::default())
            .is_empty()
    );
    Ok(())
}

#[test]
fn unrelated_character_preserves_linear_spring_response() -> Result<()> {
    use crate::physics::{Capsule, Spring};
    let mut w = World::default();
    let plate = w.spawn(Entity::default());
    w.set_box_collider(plate, BoxCollider::default())?;
    w.set_spring(plate, Spring::new(0.))?;
    w.set_motion_policy(plate, MotionPolicy::DYNAMIC)?;
    let id = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::Y),
        ..Default::default()
    });
    w.set_capsule_collider(
        id,
        Capsule {
            radius: 0.25,
            height: 1.,
            mask: u32::MAX,
        },
    )?;
    w.set_motion_policy(id, MotionPolicy::DYNAMIC)?;
    w.set_linear_body(id, LinearBody::default())?;
    let mut extra = w.clone();
    let p = Vec3::X * 50.;
    let actor = extra.spawn(Entity {
        local: Mat4::from_translation(p),
        ..Default::default()
    });
    extra.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
    extra.set_character_body(actor, CharacterBody::new(p))?;
    let mut single = Schedule::default();
    linear::register(&mut single)?;
    let mut mixed = Schedule::default();
    linear::register(&mut mixed)?;
    let domain = FixedDomain {
        name: "unrelated",
        step: Duration::from_secs_f64(1. / 60.),
        max_steps: 4,
    };
    install(&extra, &mut mixed, CharacterPhysics::new(domain, &[]))?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut w = Arc::new(w);
    let mut extra = Arc::new(extra);
    for _ in 0..50 {
        let next = ProposedMotion::next(
            extra.resolved_motion(actor)?.as_ref(),
            RootMotionRequest::new(extra.entities[&actor].local)?,
            None,
            None,
        )?;
        Arc::make_mut(&mut extra).set_typed_component(actor, PROPOSED, next);
        single.tick(&mut w, 1. / 60., &pool)?;
        mixed.tick(&mut extra, 1. / 60., &pool)?;
        assert_eq!(w.entities[&plate].local, extra.entities[&plate].local);
    }
    assert!(w.entities[&plate].local.w_axis.y < -1e-5);
    Ok(())
}

#[test]
fn character_contact_pushes_linear_and_angular_momentum_into_a_box() -> Result<()> {
    let mut world = World::default();
    let target = world.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(0.65, 0.55, 0.)),
        ..Default::default()
    });
    world.set_box_collider(target, BoxCollider::default())?;
    world.set_motion_policy(target, MotionPolicy::DYNAMIC)?;
    world.set_linear_body(
        target,
        LinearBody {
            acceleration: Vec3::ZERO,
            ..Default::default()
        },
    )?;
    world.set_angular_body(
        target,
        AngularBody {
            inertia: Vec3::splat(0.2),
            momentum: Vec3::ZERO,
            torque: Vec3::ZERO,
        },
    )?;
    let actor = world.spawn(Entity::default());
    world.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
    let mut body = CharacterBody::new(Vec3::ZERO);
    body.particle.mass = 1.;
    body.particle.momentum = Vec3::X * 2.;
    body.settings.air_control = 0.;
    world.set_character_body(actor, body)?;
    let p = ProposedMotion::next(None, RootMotionRequest::new(Mat4::IDENTITY)?, None, None)?;
    world.set_typed_component(actor, PROPOSED, p);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut s = schedule(&world)?;
    let mut w = Arc::new(world);
    s.tick(&mut w, 1. / 60., &pool)?;
    let box_body = w.linear_body(target)?.unwrap();
    assert!(box_body.momentum.x > 0.);
    assert!(
        (w.character_body(actor)?.unwrap().particle.momentum.x + box_body.momentum.x - 2.).abs()
            < 1e-5
    );
    assert!(w.angular_body(target)?.unwrap().momentum.length() > 1e-4);
    Ok(())
}
