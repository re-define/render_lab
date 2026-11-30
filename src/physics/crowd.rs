//! World-space character capsule snapshot for RVO crowd steering and neighbor queries.
use crate::scene::Id;
use glam::Vec3;
use std::sync::Arc;

pub const CROWD_SNAPSHOT: &str = "engine.physics.crowd_snapshot";

/// World-space capsule state of an active character published for crowd steering and avoidance.
#[derive(Clone, Copy, Debug)]
pub struct CharacterProxy {
    pub id: Id,
    pub world_pos: Vec3,
    pub world_vel: Vec3,
    pub radius: f32,
    pub height: f32,
    pub crowd_separation: bool,
}

#[derive(Clone, Default)]
pub struct CrowdSnapshot(pub Arc<Vec<CharacterProxy>>);

impl CrowdSnapshot {
    pub fn neighbors(
        &self,
        self_id: Id,
        world_pos: Vec3,
        max_dist: f32,
    ) -> impl Iterator<Item = &CharacterProxy> {
        let max_sq = max_dist * max_dist;
        self.0.iter().filter(move |other| {
            other.id != self_id
                && other.crowd_separation
                && (other.world_pos.y - world_pos.y).abs() < other.height.max(1.6)
                && (other.world_pos.x - world_pos.x).powi(2)
                    + (other.world_pos.z - world_pos.z).powi(2)
                    <= max_sq
        })
    }
}
