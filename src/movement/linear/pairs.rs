//! Deterministic pair contact integration delegating narrow-phase & iterative sequential
//! impulses to `crate::physics::rigid`.
use super::*;
use crate::physics::{
    BoxCollider, Capsule,
    rigid::{RigidShape, RigidSolverBody, solve_rigid_pairs},
};

pub(super) fn resolve(
    outcomes: &mut [BodyOutcome],
    cx: &SystemContext<'_>,
    query: &CollisionWorld,
) -> Result<()> {
    if outcomes.len() < 2 {
        return Ok(());
    }
    let mut bodies = Vec::new();
    for (index, o) in outcomes.iter().enumerate() {
        let Some(sim) = o.simulated else { continue };
        let frame = query.parent_world(o.id);
        let (scale, rot, _) = o.local_before.to_scale_rotation_translation();
        let rot = sim.rotation.unwrap_or(rot);
        let world = frame * Mat4::from_scale_rotation_translation(scale, rot, sim.position);
        let position = world.w_axis.truncate();
        let (shape, mask) = if let Some(c) = cx.component::<BoxCollider>(o.id, COLLIDER)? {
            if !c.surface.physical() {
                continue;
            }
            (RigidShape::Box(c.box_transform(world)), c.layers)
        } else if let Some(c) = cx.component::<Capsule>(o.id, CAPSULE)? {
            // Upright proxies are authored in parent metres independently of mesh scale.
            let shape = *c;
            (
                RigidShape::Capsule {
                    sole: position - Vec3::Y * (0.5 * shape.height),
                    shape,
                },
                shape.mask,
            )
        } else {
            continue;
        };
        let parent_rotation = frame.to_scale_rotation_translation().1;
        let angular = if o.angular_after.is_some() {
            o.angular_after
        } else {
            cx.component::<AngularBody>(o.id, ANGULAR_BODY)?.map(|a| *a)
        };
        bodies.push(RigidSolverBody {
            index,
            id: o.id,
            mask,
            shape,
            bounds: shape.bounds(),
            position,
            frame,
            orientation: parent_rotation * rot,
            parent_rotation,
            angular,
            spin_changed: false,
            inverse_mass: 1. / o.body_after.mass,
            velocity: frame.transform_vector3(o.body_after.momentum / o.body_after.mass),
            restitution: o.body_after.restitution,
            correction: Vec3::ZERO,
            support: None,
        });
    }
    let cfg = crate::config::simulation::movement();
    solve_rigid_pairs(
        &mut bodies,
        cfg.linear_support_friction,
        cfg.walkable_normal_y,
    );
    for b in bodies {
        if b.correction == Vec3::ZERO
            && !b.spin_changed
            && b.support.is_none()
            && b.velocity
                == b.frame.transform_vector3(
                    outcomes[b.index].body_after.momentum / outcomes[b.index].body_after.mass,
                )
        {
            continue;
        }
        let o = &mut outcomes[b.index];
        let inverse = b.frame.inverse();
        let sleeping = b.should_sleep();
        o.body_after.momentum = if sleeping {
            Vec3::ZERO
        } else {
            inverse.transform_vector3(b.velocity) * o.body_after.mass
        };
        o.simulated.as_mut().unwrap().position += inverse.transform_vector3(b.correction);
        if b.spin_changed {
            o.angular_after = b.angular.map(|mut a| {
                if sleeping {
                    a.momentum = Vec3::ZERO;
                }
                a
            });
        }
        if b.support.is_some() {
            o.support = b.support;
            o.body_after.support = b.support
        }
    }
    Ok(())
}
