//! Numbered character proposals select a persistent mode. Mode drivers execute on the same
//! fixed clock as the root, before its ordinary capsule sweep and crowd resolution.
use super::{CharacterBody, ProposedMotion};
use crate::{physics::CollisionWorld, scene::Id};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

pub const LADDER: u32 = 1;
/// Motion-warped obstacle vaulting and high-ledge mantling mode.
pub const VAULT_MANTLE: u32 = 2;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum ModeChange {
    Enter {
        key: u32,
        attachment: Option<Id>,
        axis: Vec3,
    },
    Release,
}

impl ModeChange {
    pub(crate) fn valid(self) -> bool {
        match self {
            Self::Release => true,
            Self::Enter { key, axis, .. } => key != 0 && axis.is_finite() && axis.is_normalized(),
        }
    }
}

/// An attached mode's axis is expressed in the attachment's local coordinates.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ModeState {
    pub key: u32,
    pub attachment: Option<Id>,
    pub axis: Vec3,
    /// Mode-owned serialized parameters.
    pub parameters: Vec3,
    previous_frame: Option<Mat4>,
}

impl ModeState {
    pub fn new(key: u32, attachment: Option<Id>, axis: Vec3) -> Self {
        Self {
            key,
            attachment,
            axis,
            parameters: Vec3::ZERO,
            previous_frame: None,
        }
    }
    pub(super) fn rebase(&mut self, shift: Vec3) {
        if self.attachment.is_some()
            && let Some(m) = &mut self.previous_frame
        {
            m.w_axis -= shift.extend(0.)
        }
    }
    pub(crate) fn valid(self) -> bool {
        self.key != 0
            && self.axis.is_normalized()
            && self.parameters.is_finite()
            && self
                .previous_frame
                .is_none_or(|m| m.is_finite() && m.determinant().abs() > 1e-12)
    }
}

pub struct ModeFrame {
    pub velocity: Vec3,
    pub desired_velocity: Vec3,
    pub carrier_velocity: Vec3,
    pub axis: Vec3,
    pub dt: f32,
}

/// Entry and exit receive the last resolved parent-space velocity. A step returns total velocity.
pub struct ModeDefinition {
    pub key: u32,
    pub enter: fn(&mut ModeState, Vec3) -> Result<()>,
    pub step: fn(&mut ModeState, &ModeFrame) -> Result<Vec3>,
    pub exit: fn(&ModeState, Vec3) -> Result<Vec3>,
}

static CLIMB: ModeDefinition = ModeDefinition {
    key: LADDER,
    enter: |state, _| {
        ensure!(state.attachment.is_some(), "ladder needs an attachment");
        Ok(())
    },
    step: |_, frame| {
        Ok(frame.carrier_velocity + frame.axis * frame.desired_velocity.dot(frame.axis))
    },
    exit: |_, v| Ok(v),
};

static VAULT_MODE: ModeDefinition = ModeDefinition {
    key: VAULT_MANTLE,
    enter: |_, _| Ok(()),
    step: |_, frame| Ok(frame.carrier_velocity + frame.desired_velocity),
    exit: |_, v| Ok(v.clamp_length_max(12.0)),
};

pub(super) fn validate_registry(modes: &[ModeDefinition]) -> Result<()> {
    let mut keys = std::collections::BTreeSet::from([LADDER, VAULT_MANTLE]);
    for mode in modes {
        ensure!(
            mode.key != 0 && keys.insert(mode.key),
            "duplicate or reserved movement mode {}",
            mode.key
        );
    }
    Ok(())
}

fn definition(key: u32, modes: &[ModeDefinition]) -> Result<&ModeDefinition> {
    [&CLIMB, &VAULT_MODE]
        .into_iter()
        .chain(modes)
        .find(|m| m.key == key)
        .with_context(|| format!("unknown movement mode {key}"))
}

pub(super) fn update(
    actor: Id,
    body: &mut CharacterBody,
    intent: &ProposedMotion,
    query: &CollisionWorld,
    modes: &[ModeDefinition],
    dt: f32,
) -> Result<Option<Vec3>> {
    let frame = |id| query.attachment_frame(actor, id, body.capsule.mask);
    let expired = body
        .mode
        .is_some_and(|s| s.attachment.is_some_and(|id| frame(id).is_none()));
    if (intent.mode_change.is_some() || expired)
        && let Some(old) = body.mode.take()
    {
        let velocity = (definition(old.key, modes)?.exit)(&old, body.particle.velocity())?;
        ensure!(velocity.is_finite(), "invalid mode exit velocity");
        body.particle.momentum = velocity * body.particle.mass;
    }
    if let Some(ModeChange::Enter {
        key,
        attachment,
        axis,
    }) = intent.mode_change
    {
        let previous_frame = attachment
            .map(|id| frame(id).context("missing movement mode attachment"))
            .transpose()?;
        let mut state = ModeState {
            key,
            attachment,
            axis,
            previous_frame,
            parameters: Vec3::ZERO,
        };
        (definition(key, modes)?.enter)(&mut state, body.particle.velocity())?;
        body.mode = Some(state);
        body.support = None;
        body.base_velocity = Vec3::ZERO;
        body.flight_time = 0.;
    }
    let Some(state) = &mut body.mode else {
        return Ok(None);
    };
    let current = state.attachment.and_then(frame).unwrap_or(Mat4::IDENTITY);
    let at = body.particle.position;
    let carrier_velocity = state.previous_frame.map_or(Vec3::ZERO, |old| {
        (current.transform_point3(old.inverse().transform_point3(at)) - at) / dt
    });
    let input = ModeFrame {
        velocity: body.particle.velocity(),
        desired_velocity: intent.mode_velocity,
        carrier_velocity,
        axis: current.transform_vector3(state.axis).normalize(),
        dt,
    };
    let velocity = (definition(state.key, modes)?.step)(state, &input)?;
    state.previous_frame = Some(current);
    ensure!(
        velocity.is_finite() && state.valid(),
        "invalid movement mode output"
    );
    Ok(Some(velocity))
}
