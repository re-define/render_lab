//! Contact response between a character particle and an ordinary simulated box. Each
//! character accumulates impulses locally. The mover commits them in entity order.
use crate::{
    engine::SystemContext,
    movement::linear::{LINEAR_BODY, LinearBody},
    physics::{ANGULAR_BODY, AngularBody, ColliderCandidate, CollisionWorld, Particle},
    scene::{Id, MotionPolicy},
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use std::collections::BTreeMap;

#[derive(Default, Clone, Copy)]
pub(super) struct Reaction {
    pub linear: Vec3,
    pub angular: Vec3,
}

struct Other {
    to_parent: Mat4,
    center: Vec3,
    rotation: Quat,
    inertia: Option<Vec3>,
    inverse_mass: f32,
    velocity: Vec3,
    spin: Vec3,
    reaction: Reaction,
}

impl Other {
    fn inverse_inertia(&self, j: Vec3) -> Vec3 {
        self.inertia.map_or(Vec3::ZERO, |i| {
            self.rotation * ((self.rotation.conjugate() * j) / i)
        })
    }
    fn effective_mass(&self, r: Vec3, n: Vec3) -> f32 {
        self.inverse_mass + self.inverse_inertia(r.cross(n)).cross(r).dot(n)
    }
    fn respond(&mut self, p: &mut Particle, at: Vec3, n: Vec3, friction: f32) -> Vec3 {
        let r = at - self.center;
        let rel = p.velocity() - (self.velocity + self.spin.cross(r));
        let vn = rel.dot(n);
        if vn >= 0. {
            return Vec3::ZERO;
        }
        let j = -vn / (1. / p.mass + self.effective_mass(r, n));
        let mut impulse = n * j;
        if let Some(t) = (rel - n * vn).try_normalize() {
            let jt = (rel.dot(t) / (1. / p.mass + self.effective_mass(r, t))).min(friction * j);
            impulse -= jt * t;
        }
        p.impulse(impulse);
        self.velocity -= impulse * self.inverse_mass;
        self.spin -= self.inverse_inertia(r.cross(impulse));
        let j_parent = self.to_parent.transform_vector3(-impulse);
        self.reaction.linear += j_parent;
        self.reaction.angular += self.to_parent.transform_vector3(r).cross(j_parent);
        impulse
    }
}

#[derive(Default)]
pub(super) struct Contacts(BTreeMap<Id, Other>);

impl Contacts {
    pub fn sample(
        &mut self,
        cx: &SystemContext<'_>,
        q: &CollisionWorld,
        actor: Id,
        candidates: &[ColliderCandidate],
    ) -> Result<()> {
        if cx.component_owners(LINEAR_BODY)?.is_empty() {
            return Ok(());
        }
        for c in candidates {
            if self.0.contains_key(&c.id) || !cx.region_contact_ready(c.id) {
                continue;
            }
            let Some(body) = cx.component::<LinearBody>(c.id, LINEAR_BODY)? else {
                continue;
            };
            if cx.motion_policy(c.id, MotionPolicy::KINEMATIC)? != MotionPolicy::DYNAMIC {
                continue;
            }
            let Some((parent, root)) = q.body_frames(actor, c.id) else {
                continue;
            };
            let angular = cx.component::<AngularBody>(c.id, ANGULAR_BODY)?;
            let orientation = root.to_scale_rotation_translation().1;
            let parent_rotation = parent.to_scale_rotation_translation().1;
            let spin = angular.as_ref().map_or(Vec3::ZERO, |a| {
                orientation
                    * ((orientation.conjugate() * (parent_rotation * a.momentum)) / a.inertia)
            });
            self.0.insert(
                c.id,
                Other {
                    to_parent: parent.inverse(),
                    center: root.w_axis.truncate(),
                    rotation: orientation,
                    inertia: angular.map(|a| a.inertia),
                    inverse_mass: 1. / body.mass,
                    velocity: parent.transform_vector3(body.momentum / body.mass),
                    spin,
                    reaction: Reaction::default(),
                },
            );
        }
        Ok(())
    }
    pub fn respond(
        &mut self,
        id: Id,
        p: &mut Particle,
        at: Vec3,
        n: Vec3,
        friction: f32,
    ) -> Option<Vec3> {
        self.0.get_mut(&id).map(|o| o.respond(p, at, n, friction))
    }
    pub fn reactions(self) -> Vec<(Id, Reaction)> {
        self.0
            .into_iter()
            .filter_map(|(id, o)| {
                (o.reaction.linear != Vec3::ZERO || o.reaction.angular != Vec3::ZERO)
                    .then_some((id, o.reaction))
            })
            .collect()
    }
}

pub(super) fn commit(
    cx: &mut SystemContext<'_>,
    reactions: impl Iterator<Item = (Id, Reaction)>,
) -> Result<()> {
    let mut sums: BTreeMap<Id, Reaction> = BTreeMap::new();
    for (id, r) in reactions {
        let t = sums.entry(id).or_default();
        t.linear += r.linear;
        t.angular += r.angular;
    }
    for (id, r) in sums {
        if let Some(mut body) = cx.component::<LinearBody>(id, LINEAR_BODY)?.map(|b| *b) {
            body.momentum += r.linear;
            cx.set_bound_state(id, LINEAR_BODY, body)?;
        }
        if let Some(mut spin) = cx.component::<AngularBody>(id, ANGULAR_BODY)?.map(|a| *a) {
            spin.momentum += r.angular;
            cx.set_bound_state(id, ANGULAR_BODY, spin)?;
        }
    }
    Ok(())
}
