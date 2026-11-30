//! Bind the two hierarchy paths once. Simulation reads only the transforms between
//! the actor's parent and the fixture's parent, plus the fixture itself.
use super::*;

pub(super) struct Fixture {
    pub id: Id,
    actor_parents: Vec<Id>,
    fixture_parents: Vec<Id>,
}

impl Fixture {
    pub fn bind(world: &World, actor: Id, id: Id) -> Result<Self> {
        let ancestors = |id: Id| -> Result<Vec<Id>> {
            let mut path = Vec::new();
            let mut at = world
                .entities
                .get(&id)
                .context("missing interaction fixture or actor")?
                .parent;
            while let Some(parent) = at {
                ensure!(
                    path.len() < world.entities.len(),
                    "cyclic interaction fixture hierarchy"
                );
                path.push(parent);
                at = world
                    .entities
                    .get(&parent)
                    .context("missing fixture ancestor")?
                    .parent;
            }
            path.reverse();
            Ok(path)
        };
        let mut actor_parents = ancestors(actor)?;
        let mut fixture_parents = ancestors(id)?;
        let shared = actor_parents
            .iter()
            .zip(&fixture_parents)
            .take_while(|(a, b)| a == b)
            .count();
        actor_parents.drain(..shared);
        fixture_parents.drain(..shared);
        Ok(Self {
            id,
            actor_parents,
            fixture_parents,
        })
    }
    pub fn reads(&self) -> impl Iterator<Item = Id> + '_ {
        self.actor_parents
            .iter()
            .chain(&self.fixture_parents)
            .copied()
            .chain(std::iter::once(self.id))
    }
    pub fn parent_to_actor(&self, mut local: impl FnMut(Id) -> Result<Mat4>) -> Result<Mat4> {
        let mut actor = Mat4::IDENTITY;
        for &id in &self.actor_parents {
            actor *= local(id)?;
        }
        ensure!(
            actor.determinant().abs() > 1e-12,
            "singular character parent frame"
        );
        let mut transform = actor.inverse();
        for &id in &self.fixture_parents {
            transform *= local(id)?;
        }
        Ok(transform)
    }
    pub fn relative(&self, mut local: impl FnMut(Id) -> Result<Mat4>) -> Result<Mat4> {
        if self.actor_parents.is_empty() && self.fixture_parents.is_empty() {
            return local(self.id);
        }
        Ok(self.parent_to_actor(&mut local)? * local(self.id)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_query_tracks_an_independent_moving_parent() -> Result<()> {
        let mut w = World::default();
        let common = w.spawn(Entity::default());
        let carrier = w.spawn(Entity {
            parent: Some(common),
            local: Mat4::from_rotation_y(0.9),
            ..Default::default()
        });
        let actor = w.spawn(Entity {
            parent: Some(carrier),
            ..Default::default()
        });
        let arm = w.spawn(Entity {
            parent: Some(common),
            local: Mat4::from_translation(Vec3::new(1., 2., 3.)),
            ..Default::default()
        });
        let marker = w.spawn(Entity {
            parent: Some(arm),
            local: Mat4::from_translation(Vec3::Z),
            ..Default::default()
        });
        let target = Fixture::bind(&w, actor, marker)?;
        assert!(!target.reads().any(|id| id == common));
        for angle in [0., 0.6, 1.3] {
            w.set_local(
                arm,
                Mat4::from_rotation_z(angle) * Mat4::from_translation(Vec3::X),
            )?;
            let matrices = w.transforms()?;
            let expected = matrices[&carrier].inverse() * matrices[&marker];
            assert!(expected.abs_diff_eq(target.relative(|id| Ok(w.entities[&id].local))?, 1e-5));
        }
        Ok(())
    }
}
