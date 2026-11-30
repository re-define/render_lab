//! UAF `IGroupSynchronization`: leader/follower normalized cycle phase synchronization across layers.
use std::collections::BTreeMap;

/// Normalized cycle phases `[0.0, 1.0)` shared between locomotion leaders and overlay/blend-space followers.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SyncGroupTable {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    phases: BTreeMap<String, f32>,
}

impl SyncGroupTable {
    pub fn clear(&mut self) {
        self.phases.clear();
    }

    /// Publish a normalized phase in `[0.0, 1.0)` as the leader of `group`.
    pub fn set_leader_phase(&mut self, group: impl Into<String>, phase: f32) {
        if phase.is_finite() {
            self.phases.insert(group.into(), phase.rem_euclid(1.0));
        }
    }

    /// Read the current normalized phase of `group`, if any leader has published one.
    pub fn phase(&self, group: &str) -> Option<f32> {
        self.phases.get(group).copied()
    }
}
