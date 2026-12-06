//! Silver Wolf locomotion rate config delegating trajectory integration to `crate::animation::runtime::locomotion`.
pub(super) use crate::animation::runtime::locomotion::{
    LocomotionRates, ObservedMotion as Observed, Travel,
};
use glam::Vec2;

static RATES: std::sync::LazyLock<crate::config::Checked<LocomotionRates>> =
    std::sync::LazyLock::new(|| {
        crate::config::Checked::load(
            "silver-motion.json",
            include_str!("../../../../config/silver-motion.json"),
            LocomotionRates::validate,
        )
    });

pub(super) fn validate() -> anyhow::Result<()> {
    if let Some(error) = &RATES.error {
        anyhow::bail!("{error}");
    }
    Ok(())
}

pub(super) fn travel(
    velocity: Vec2,
    acceleration: Vec2,
    yaw_rate: f32,
    target: Vec2,
    target_turn: f32,
    time: f32,
) -> Travel {
    crate::animation::runtime::locomotion::travel(
        RATES.values,
        velocity,
        acceleration,
        yaw_rate,
        target,
        target_turn,
        time,
    )
}
