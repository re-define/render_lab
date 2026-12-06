//! World-space character capsule snapshot for RVO crowd steering and neighbor queries,
//! plus a uniform hash grid shared by crowd steering and capsule separation.
use crate::scene::Id;
use glam::Vec3;
use std::{collections::HashMap, sync::Arc};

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

/// Uniform XZ hash grid over item indices. Queries return candidates in ascending index
/// order so callers stay deterministic regardless of hash iteration order.
#[derive(Clone, Debug, Default)]
pub struct PlanarGrid {
    cell: f32,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl PlanarGrid {
    pub fn build(cell: f32, positions: impl IntoIterator<Item = Vec3>) -> Self {
        let cell = cell.max(1e-3);
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, p) in positions.into_iter().enumerate() {
            cells.entry(Self::key(cell, p)).or_default().push(i as u32);
        }
        Self { cell, cells }
    }

    fn key(cell: f32, p: Vec3) -> (i32, i32) {
        ((p.x / cell).floor() as i32, (p.z / cell).floor() as i32)
    }

    /// Indices of items whose cell overlaps the XZ disc `(center, radius)`, sorted ascending.
    pub fn query_into(&self, center: Vec3, radius: f32, out: &mut Vec<u32>) {
        out.clear();
        if self.cells.is_empty() {
            return;
        }
        let lo = Self::key(self.cell, center - Vec3::splat(radius));
        let hi = Self::key(self.cell, center + Vec3::splat(radius));
        for x in lo.0..=hi.0 {
            for z in lo.1..=hi.1 {
                if let Some(items) = self.cells.get(&(x, z)) {
                    out.extend_from_slice(items);
                }
            }
        }
        out.sort_unstable();
    }
}

/// One participant in horizontal capsule-vs-capsule separation (world space).
#[derive(Clone, Copy, Debug)]
pub struct SeparationBody {
    pub position: Vec3,
    pub radius: f32,
    pub height: f32,
    pub mass: f32,
    pub enabled: bool,
}

/// Mass-weighted horizontal push-out between overlapping vertical capsules.
/// Pairs are visited in ascending `(i, j)` order with Gauss-Seidel accumulation like a
/// brute-force double loop, but candidates come from a uniform grid (`O(n)` for sparse crowds).
/// Pairs initially farther apart than two diameters are not revisited within one call.
pub fn separate_capsules(bodies: &[SeparationBody]) -> Vec<Vec3> {
    let mut pushed = vec![Vec3::ZERO; bodies.len()];
    let max_radius = bodies
        .iter()
        .filter(|b| b.enabled)
        .map(|b| b.radius)
        .fold(0f32, f32::max);
    if max_radius <= 0. || bodies.len() < 2 {
        return pushed;
    }
    let reach = 4. * max_radius;
    let grid = PlanarGrid::build(reach, bodies.iter().map(|b| b.position));
    let mut candidates = Vec::new();
    for i in 0..bodies.len() {
        let a = bodies[i];
        if !a.enabled {
            continue;
        }
        grid.query_into(a.position, reach, &mut candidates);
        for &j in candidates.iter().filter(|&&j| j as usize > i) {
            let j = j as usize;
            let b = bodies[j];
            if !b.enabled {
                continue;
            }
            let pa = a.position + pushed[i];
            let pb = b.position + pushed[j];
            if pa.y + a.height <= pb.y || pb.y + b.height <= pa.y {
                continue;
            }
            let min_dist = a.radius + b.radius;
            let diff = Vec3::new(pa.x - pb.x, 0., pa.z - pb.z);
            let dist_sq = diff.length_squared();
            if dist_sq < min_dist * min_dist {
                let dist = dist_sq.sqrt();
                let dir = if dist > 1e-5 { diff / dist } else { Vec3::X };
                let overlap = min_dist - dist;
                let inv_total = 1. / (a.mass + b.mass);
                pushed[i] += dir * (overlap * b.mass * inv_total);
                pushed[j] -= dir * (overlap * a.mass * inv_total);
            }
        }
    }
    pushed
}

#[derive(Clone, Default)]
pub struct CrowdSnapshot {
    proxies: Arc<Vec<CharacterProxy>>,
    grid: Arc<PlanarGrid>,
}

impl CrowdSnapshot {
    pub fn new(proxies: Vec<CharacterProxy>) -> Self {
        let grid = PlanarGrid::build(
            crate::config::simulation::movement().crowd_neighbor_radius_m,
            proxies.iter().map(|p| p.world_pos),
        );
        Self {
            proxies: Arc::new(proxies),
            grid: Arc::new(grid),
        }
    }

    pub(crate) fn rebased(&self, shift: Vec3) -> Self {
        Self::new(
            self.proxies
                .iter()
                .map(|p| CharacterProxy {
                    world_pos: p.world_pos - shift,
                    ..*p
                })
                .collect(),
        )
    }

    /// Characters within `max_dist` (XZ) and a similar height band, in ascending snapshot order.
    pub fn neighbors<'a>(
        &'a self,
        self_id: Id,
        world_pos: Vec3,
        max_dist: f32,
        candidates: &'a mut Vec<u32>,
    ) -> impl Iterator<Item = &'a CharacterProxy> {
        self.grid.query_into(world_pos, max_dist, candidates);
        let max_sq = max_dist * max_dist;
        candidates
            .iter()
            .map(|&i| &self.proxies[i as usize])
            .filter(move |other| {
                other.id != self_id
                    && other.crowd_separation
                    && (other.world_pos.y - world_pos.y).abs() < other.height.max(1.6)
                    && (other.world_pos.x - world_pos.x).powi(2)
                        + (other.world_pos.z - world_pos.z).powi(2)
                        <= max_sq
            })
    }
}

impl crate::scene::SpatialResource for CrowdSnapshot {
    fn rebased(&self, shift: Vec3) -> Self {
        CrowdSnapshot::rebased(self, shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_neighbors_match_brute_force_in_order() {
        let proxies: Vec<_> = (0..200)
            .map(|i| {
                let f = i as f32;
                CharacterProxy {
                    id: i,
                    world_pos: Vec3::new((f * 1.37).sin() * 9., 0., (f * 0.71).cos() * 9.),
                    world_vel: Vec3::ZERO,
                    radius: 0.18,
                    height: 1.45,
                    crowd_separation: i % 7 != 0,
                }
            })
            .collect();
        let snapshot = CrowdSnapshot::new(proxies.clone());
        let mut candidates = Vec::new();
        for p in &proxies {
            let fast: Vec<_> = snapshot
                .neighbors(p.id, p.world_pos, 2.6, &mut candidates)
                .map(|o| o.id)
                .collect();
            let slow: Vec<_> = proxies
                .iter()
                .filter(|o| {
                    o.id != p.id
                        && o.crowd_separation
                        && Vec3::new(
                            o.world_pos.x - p.world_pos.x,
                            0.,
                            o.world_pos.z - p.world_pos.z,
                        )
                        .length_squared()
                            <= 2.6 * 2.6
                })
                .map(|o| o.id)
                .collect();
            assert_eq!(fast, slow);
        }
    }
}
