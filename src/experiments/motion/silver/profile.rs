//! Named animation assets used when a player does not override its semantic rig or action timings.
use super::*;
use crate::animation::RigMap;
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Deserialize)]
pub(super) struct Profile {
    pub clips: BTreeMap<String, search::Candidate>,
    pub rig: RigMap,
    pub actions: Actions,
}

pub(super) static DEFAULT: LazyLock<Profile> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../assets/motion/character-profile.json"
    ))
    .expect("invalid bundled character profile")
});

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum RootSource {
    #[default]
    Controller,
    Clip,
}

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Action {
    pub flight: Option<Flight>,
    /// Start, fully planted, start of release, end in source frames at 30 Hz.
    pub palm: Option<[f32; 4]>,
}
impl Action {
    pub fn validate(self, end: f32) -> Result<()> {
        if let Some(f) = self.flight {
            ensure!(
                f.takeoff > 0.
                    && f.takeoff < f.landing
                    && f.landing <= end
                    && f.impulse_scale.is_finite()
                    && f.impulse_scale > 0.,
                "invalid flight event"
            );
        }
        if let Some([a, b, c, d]) = self.palm {
            ensure!(
                a >= 0. && a < b && b <= c && c < d && d <= end,
                "invalid palm contact window"
            );
        }
        Ok(())
    }
    pub fn palm_weight(self, frame: f32) -> f32 {
        let Some([start, planted, release, end]) = self.palm else {
            return 0.;
        };
        let smooth = |t: f32| {
            let t = t.clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        smooth((frame - start) / (planted - start)) * smooth((end - frame) / (end - release))
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Flight {
    pub takeoff: f32,
    pub landing: f32,
    pub impulse_scale: f32,
}
impl Flight {
    pub fn crossed_takeoff(self, previous: f32, current: f32) -> bool {
        previous < self.takeoff && current >= self.takeoff
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Actions {
    pub jump: Action,
    pub vault: Action,
    pub duck: Action,
}
