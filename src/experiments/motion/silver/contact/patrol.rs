//! Walking agents share character assets and use world colliders and a yielding footbridge.
use super::*;
use glam::Vec3Swizzles;

pub(super) fn prepare(w: &mut World) -> Result<()> {
    let id = actor(w).context("missing patrol actor")?;
    let mut c = w
        .typed_component::<Contact>(id, SETTING)?
        .unwrap()
        .into_owned();
    // Keep one finite ground support, a real spring plank, and the rig's inert target.
    let plate = c.plate.context("missing patrol spring plank")?;
    let shape = w.entities[&c.floor].instance.as_ref().unwrap().mesh;
    let lamp = w.entities[&c.target].instance.as_ref().unwrap().mesh;
    let remove: Vec<_> = w
        .entities
        .iter()
        .filter_map(|(&k, e)| {
            (k != c.floor
                && k != plate
                && k != c.target
                && e.instance
                    .as_ref()
                    .is_some_and(|p| p.mesh == shape || p.mesh == lamp))
            .then_some(k)
        })
        .collect();
    for k in remove {
        w.entities.remove(&k);
    }
    let floor = w.entities.get_mut(&c.floor).unwrap();
    floor.instance = None;
    floor.local = Mat4::from_scale_rotation_translation(
        Vec3::new(6.2, 0.4, 12.),
        Quat::IDENTITY,
        Vec3::new(0., -0.2, 0.),
    );
    w.entities.get_mut(&c.target).unwrap().instance = None;
    let plank = w.entities.get_mut(&plate).unwrap();
    plank.name = "Trail footbridge".into();
    plank.local = Mat4::from_scale_rotation_translation(
        Vec3::new(2.5, 0.10, 1.65),
        Quat::from_rotation_z(0.034),
        Vec3::new(0., 0.10, 0.),
    );
    let material = plank.instance.as_ref().unwrap().material.unwrap();
    w.entities
        .get_mut(&material)
        .unwrap()
        .material
        .as_mut()
        .unwrap()
        .base_color = [0.23, 0.137, 0.064, 1.];
    c.course = None;
    c.hand_ik = false;
    c.patrol_waypoint = Some(0);
    w.set_typed_component(id, SETTING, c);
    Ok(())
}

mod sidewalk;
pub(in crate::experiments) use sidewalk::sidewalks;
pub(super) use sidewalk::steer_sidewalk;

pub(super) fn destination(
    next: &mut usize,
    position: Vec3,
    points: Option<&[Vec3; 4]>,
) -> (Vec3, f32) {
    const POINTS: [Vec3; 4] = [
        Vec3::new(0.72, 0., 3.8),
        Vec3::new(-0.85, 0., 4.0),
        Vec3::new(-0.72, 0., -3.8),
        Vec3::new(0.85, 0., -4.),
    ];
    let points = points.unwrap_or(&POINTS);
    *next %= points.len();
    if position.xz().distance(points[*next].xz()) < 0.30 {
        *next = (*next + 1) % points.len();
    }
    let goal = points[*next];
    let delta = goal - position;
    (goal, delta.x.atan2(delta.z))
}

/// Squared planar distances to the same fully engaged support anchors before and after foot IK.
#[derive(Clone, Copy, Default)]
pub struct FootResidual {
    pub samples: u32,
    pub authored_sq: f32,
    pub solved_sq: f32,
}

#[derive(Default)]
pub struct Sample {
    pub actors: usize,
    pub residual: FootResidual,
    pub paired: usize,
    pub grounded: usize,
    pub planted: usize,
    pub on_plank: usize,
    pub observed: usize,
    pub max_root_error: f32,
}
pub fn sample(w: &World) -> Result<Sample> {
    let mut sample = Sample::default();
    for &id in w.entities.component_owners(SETTING) {
        let c = w
            .typed_component::<Contact>(id, SETTING)?
            .context("missing patrol state")?;
        let p = player(w, id)?;
        sample.actors += 1;
        sample.residual.samples += c.foot_residual.samples;
        sample.residual.authored_sq += c.foot_residual.authored_sq;
        sample.residual.solved_sq += c.foot_residual.solved_sq;
        sample.observed += usize::from(p.observed.is_some());
        if let Some(solved) = w.typed_component::<ResolvedMotion>(id, RESOLVED)? {
            let proposal = w
                .typed_component::<ProposedMotion>(id, PROPOSED)?
                .context("missing motion proposal")?;
            sample.paired += usize::from(proposal.step == solved.step);
            sample.grounded += usize::from(solved.support.is_some());
            sample.on_plank +=
                usize::from(solved.support.is_some_and(|sup| {
                    c.plate == Some(sup) || w.entities.has_component(sup, SPRING)
                }));
            sample.max_root_error = sample.max_root_error.max(
                w.entities[&id]
                    .local
                    .w_axis
                    .truncate()
                    .distance(solved.root_local.w_axis.truncate()),
            );
        }
        sample.planted += usize::from(c.feet.iter().any(|f| f.anchor.is_some() && !f.releasing));
    }
    Ok(sample)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sidewalk_return_follows_the_curve_without_crossing_the_lane_sideways() -> Result<()> {
        let mut world = patrol_world(1, |_| Mat4::IDENTITY)?;
        sidewalks(&mut world, 13.)?;
        let id = world.entities.component_owners(SETTING)[0];
        let mut world = Arc::new(world);
        let mut schedule = Schedule::default();
        install(&world, &mut schedule)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut turning = 0;
        let mut returned = false;
        let mut last = world.entities[&id].local;
        for step in 0..1100 {
            schedule.tick(&mut world, 1. / 60., &pool)?;
            let m = world.entities[&id].local;
            let p = m.w_axis.truncate();
            let f = m.z_axis.truncate().normalize();
            let old = last.z_axis.truncate().normalize();
            let rate = old.cross(f).y.atan2(old.dot(f)) * 60.;
            let velocity = (p - last.w_axis.truncate()) * 60.;
            if step > 120 && rate.abs() > 0.5 {
                turning += 1;
                assert!(velocity.dot(m.x_axis.truncate().normalize()).abs() < 0.12);
                assert!(rate.abs() < 1.6 && velocity.dot(f) > 0.55);
            }
            returned |= p.z > 6. && p.x < -0.7 && f.z < -0.95;
            last = m;
        }
        assert!(turning > 100 && returned);
        Ok(())
    }
    #[test]
    fn patrols_resolve_motion_and_use_supports_to_align_the_published_pose() -> Result<()> {
        let mut w = Arc::new(patrol_world(2, |i| {
            Mat4::from_translation(Vec3::X * (i as f32) * 8.)
        })?);
        let mut schedule = Schedule::default();
        install(&w, &mut schedule)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut authored = 0.;
        let mut solved = 0.;
        let mut locked = 0;
        let mut plank = false;
        for _ in 0..720 {
            schedule.tick(&mut w, 1. / 60., &pool)?;
            let s = sample(&w)?;
            assert_eq!(s.paired, 2);
            assert!(s.max_root_error < 0.0001);
            authored += s.residual.authored_sq;
            solved += s.residual.solved_sq;
            locked += s.residual.samples;
            plank |= s.on_plank > 0;
        }
        assert!(
            plank && locked > 0 && solved < authored,
            "plank={plank} feet={locked} before={authored} after={solved}"
        );
        Ok(())
    }
}
