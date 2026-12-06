//! Root movement authority and participation in physical queries are independent of rendering.
use super::*;

pub const MOTION_POLICY: &str = "engine.motion.policy";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mobility {
    Static,
    Movable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsParticipation {
    Off,
    QueryOnly,
    Simulated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionPolicy {
    pub mobility: Mobility,
    pub physics: PhysicsParticipation,
}

impl MotionPolicy {
    pub const STATIC: Self = Self {
        mobility: Mobility::Static,
        physics: PhysicsParticipation::Off,
    };
    pub const FIXED_COLLIDER: Self = Self {
        mobility: Mobility::Static,
        physics: PhysicsParticipation::QueryOnly,
    };
    pub const MOVING_COLLIDER: Self = Self {
        mobility: Mobility::Movable,
        physics: PhysicsParticipation::QueryOnly,
    };
    pub const KINEMATIC: Self = Self {
        mobility: Mobility::Movable,
        physics: PhysicsParticipation::Off,
    };
    pub const DYNAMIC: Self = Self {
        mobility: Mobility::Movable,
        physics: PhysicsParticipation::Simulated,
    };

    pub fn validate(self) -> Result<()> {
        ensure!(
            self.mobility == Mobility::Movable || self.physics != PhysicsParticipation::Simulated,
            "a simulated body requires a movable root"
        );
        Ok(())
    }
}

/// A module's ownership of the local root. An animation provider may delegate to a physical one.
#[derive(Clone, Copy)]
pub(crate) struct RootWriter {
    pub component: &'static str,
    policy: MotionPolicy,
    delegate: Option<&'static str>,
}

impl RootWriter {
    pub const fn new(component: &'static str, policy: MotionPolicy) -> Self {
        Self {
            component,
            policy,
            delegate: None,
        }
    }
    pub const fn delegates_to(mut self, component: &'static str) -> Self {
        self.delegate = Some(component);
        self
    }
    pub(crate) fn inputs(self) -> impl Iterator<Item = &'static str> {
        std::iter::once(self.component).chain(self.delegate)
    }
    pub(crate) fn active(self, entities: &Entities, id: Id) -> bool {
        entities.has_component(id, self.component)
            && !self
                .delegate
                .is_some_and(|other| entities.has_component(id, other))
    }
}

impl World {
    /// A contact solver, when installed on an animated root, claims its final translation.
    pub(crate) fn root_provider(&self, id: Id) -> Option<MotionPolicy> {
        self.motion_writers
            .iter()
            .find(|writer| writer.active(&self.entities, id))
            .map(|writer| writer.policy)
    }

    /// Explicit scene data overrides the default supplied by the system owning this entity.
    pub fn motion_policy(&self, id: Id, fallback: MotionPolicy) -> Result<MotionPolicy> {
        ensure!(
            self.entities.contains_key(&id),
            "motion entity does not exist"
        );
        let policy = match self.typed_component::<MotionPolicy>(id, MOTION_POLICY)? {
            Some(value) => *value,
            None => fallback,
        };
        policy.validate()?;
        Ok(policy)
    }

    pub fn set_motion_policy(&mut self, id: Id, policy: MotionPolicy) -> Result<()> {
        policy.validate()?;
        ensure!(
            self.entities.contains_key(&id),
            "motion entity does not exist"
        );
        if self.entities.has_component(id, MOTION_POLICY) {
            let previous = self.motion_policy(id, policy)?;
            if previous == policy {
                return Ok(());
            }
            // Notify registered motion subsystems (e.g. linear solver velocity/momentum handoff).
            super::hooks::run_default_motion_policy_hooks(self, id, previous, policy)?;
            for hook in self.motion_policy_hooks.clone() {
                hook(self, id, previous, policy)?;
            }
        }
        self.set_typed_component(id, MOTION_POLICY, policy);
        Ok(())
    }
}
