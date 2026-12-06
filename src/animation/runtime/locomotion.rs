//! Critically-damped locomotion velocity & yaw-rate trajectory integrator.
use glam::Vec2;
use serde::{Deserialize, Serialize};

/// Positive critically-damped response rates governing locomotion acceleration, braking, and yaw.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LocomotionRates {
    pub drive_rate_per_s: f32,
    pub brake_rate_per_s: f32,
    pub turn_rate_per_s: f32,
}

impl LocomotionRates {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            [
                self.drive_rate_per_s,
                self.brake_rate_per_s,
                self.turn_rate_per_s
            ]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.),
            "trajectory rates must be positive and finite"
        );
        Ok(())
    }
}

/// Measurements expressed in the character facing frame, in metres and seconds.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ObservedMotion {
    pub velocity: Vec2,
    pub blocking_normal: Option<Vec2>,
    pub planted: [bool; 2], // bank order: left, right
}

impl ObservedMotion {
    pub fn allowed(self, intent: Vec2) -> Vec2 {
        match self.blocking_normal {
            Some(n) => intent - n * intent.dot(n).min(0.),
            None => intent,
        }
    }
}

/// Integrate a critically damped velocity target and its displacement together.
/// Prediction and real movement use this same step with different time horizons.
fn integrate(
    velocity: Vec2,
    acceleration: Vec2,
    target: Vec2,
    time: f32,
    rate: f32,
) -> (Vec2, Vec2, Vec2) {
    let gap = velocity - target;
    let slope = acceleration + rate * gap;
    let decay = (-rate * time).exp();
    let area = -(-rate * time).exp_m1() / rate;
    (
        target * time + gap * area + slope * ((area - time * decay) / rate),
        target + (gap + slope * time) * decay,
        (acceleration - rate * slope * time) * decay,
    )
}

#[derive(Clone, Copy, Debug)]
pub struct Travel {
    pub displacement: Vec2,
    pub velocity: Vec2,
    pub acceleration: Vec2,
    pub turn: f32,
    pub yaw_rate: f32,
}

/// Predict the locomotion arc in the character's current facing frame. The velocity
/// springs live in local space, so movement rotates as the character turns.
pub fn travel(
    rates: LocomotionRates,
    velocity: Vec2,
    acceleration: Vec2,
    yaw_rate: f32,
    target: Vec2,
    target_turn: f32,
    time: f32,
) -> Travel {
    let rate = if target == Vec2::ZERO {
        rates.brake_rate_per_s
    } else {
        rates.drive_rate_per_s
    };
    let turn_rate = rates.turn_rate_per_s;
    let (distance, velocity_end, acceleration_end) =
        integrate(velocity, acceleration, target, time, rate);
    let yaw_at = |t: f32| {
        target_turn * t + (yaw_rate - target_turn) * (-(-turn_rate * t).exp_m1() / turn_rate)
    };
    let turning = target_turn != 0. || yaw_rate.abs() >= 0.001;
    let mut displacement = distance;
    if turning {
        let steps = ((time * 60.).ceil() as u32).max(1);
        let step = time / steps as f32;
        displacement = Vec2::ZERO;
        let mut last = Vec2::ZERO;
        for i in 1..=steps {
            let dt = i as f32 * step;
            let next = integrate(velocity, acceleration, target, dt, rate).0;
            let angle = yaw_at(dt - step * 0.5);
            let (sin, cos) = angle.sin_cos();
            let delta = next - last;
            displacement += Vec2::new(cos * delta.x + sin * delta.y, cos * delta.y - sin * delta.x);
            last = next;
        }
    }
    Travel {
        displacement,
        velocity: velocity_end,
        acceleration: acceleration_end,
        turn: if turning { yaw_at(time) } else { 0. },
        yaw_rate: if turning {
            target_turn + (yaw_rate - target_turn) * (-turn_rate * time).exp()
        } else {
            0.
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

    #[test]
    fn forecast_curves_and_matches_substeps_under_held_steering() {
        let rates = LocomotionRates {
            drive_rate_per_s: 14.0,
            brake_rate_per_s: 17.0,
            turn_rate_per_s: 11.0,
        };
        let target = Vec2::Y * 1.35;
        let seconds = 23. / 30.;
        for turn in [-1.35, 1.35] {
            let first = travel(rates, Vec2::ZERO, Vec2::ZERO, 0., target, turn, 0.2);
            let end = travel(rates, Vec2::ZERO, Vec2::ZERO, 0., target, turn, seconds);
            assert!((first.displacement.perp_dot(end.displacement)).abs() > 0.015);
            assert_eq!(end.displacement.x.signum(), turn.signum());
            assert_eq!(end.turn.signum(), turn.signum());

            let (mut velocity, mut acceleration, mut yaw_rate) = (Vec2::ZERO, Vec2::ZERO, 0.);
            let (mut position, mut yaw) = (Vec3::ZERO, 0.);
            for _ in 0..23 {
                let sample = travel(
                    rates,
                    velocity,
                    acceleration,
                    yaw_rate,
                    target,
                    turn,
                    1. / 30.,
                );
                position += Quat::from_rotation_y(yaw)
                    * Vec3::new(sample.displacement.x, 0., sample.displacement.y);
                yaw += sample.turn;
                (velocity, acceleration, yaw_rate) =
                    (sample.velocity, sample.acceleration, sample.yaw_rate);
            }
            assert!(
                position.abs_diff_eq(Vec3::new(end.displacement.x, 0., end.displacement.y), 0.001)
            );
            assert!((yaw - end.turn).abs() < 1e-5);
            let reverse = travel(rates, velocity, acceleration, yaw_rate, target, -turn, 0.03);
            assert_eq!(
                reverse.turn.signum(),
                turn.signum(),
                "yaw should not snap on reversal"
            );
        }
    }
}
