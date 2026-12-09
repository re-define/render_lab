//! Chaos-style Structure-of-Arrays (SoA) particle and collider storage with O(1) swap-remove,
//! streaming cell ownership, persistent warm-start contact cache, and rigid sleeping state.

use super::streaming::{
    CELL_SIZE, CellCoord, DynamicRigidDesc, GravityVolumeDesc, RigidControlDesc, SpringDesc,
    StaticBoxDesc, TerrainTileDesc, TurntableDesc,
};
use crate::{
    physics::{
        AngularBody, Bounds, BoxCollider, Capsule, GravitySample, GravityVolume, HeightField,
        Spring, SupportFace,
    },
    scene::{Id, IdMap},
};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;

/// Static boxes whose world X or Z extent exceeds this threshold live in the oversized bucket
/// (Unreal Chaos `FChaosLargeObjects` pattern) so large arena floors do not bloat cell buckets.
pub const OVERSIZED_EXTENT_THRESHOLD: f32 = CELL_SIZE * 1.5;

/// Number of consecutive calm supported ticks before a dynamic rigid body enters sleep.
pub const SLEEP_CONFIRM_FRAMES: u16 = 12;

/// Dense SoA container for static, platform, and anchor box colliders.
#[derive(Default)]
pub struct StaticBoxSoA {
    pub ids: Vec<Id>,
    pub cells: Vec<CellCoord>,
    pub locals: Vec<Mat4>,
    pub worlds: Vec<Mat4>,
    pub inverses: Vec<Mat4>,
    pub colliders: Vec<BoxCollider>,
    pub bounds: Vec<Bounds>,
    pub faces: Vec<Option<SupportFace>>,
    pub active: Vec<bool>,
    pub oversized: Vec<bool>,
    pub(crate) id_to_slot: IdMap<usize>,
}

impl StaticBoxSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn oversized_count(&self) -> usize {
        self.oversized.iter().filter(|&&o| o).count()
    }

    /// Insert or update a static box collider. Returns `(old_cell, old_oversized)` if replacing.
    pub fn upsert(
        &mut self,
        desc: StaticBoxDesc,
        walkable_normal_y: f32,
    ) -> Option<(CellCoord, bool)> {
        let shape_world = desc.collider.box_transform(desc.world);
        let bounds = Bounds::for_box(shape_world);
        let extents = bounds.hi - bounds.lo;
        let is_oversized =
            extents.x > OVERSIZED_EXTENT_THRESHOLD || extents.z > OVERSIZED_EXTENT_THRESHOLD;
        let inverse = if shape_world.determinant().abs() > 1e-12 {
            shape_world.inverse()
        } else {
            Mat4::IDENTITY
        };
        let face = SupportFace::from_box(desc.id, shape_world, walkable_normal_y);

        if let Some(&slot) = self.id_to_slot.get(&desc.id) {
            let prev = (self.cells[slot], self.oversized[slot]);
            self.cells[slot] = desc.cell;
            self.locals[slot] = desc.local;
            self.worlds[slot] = shape_world;
            self.inverses[slot] = inverse;
            self.colliders[slot] = desc.collider;
            self.bounds[slot] = bounds;
            self.faces[slot] = face;
            self.active[slot] = desc.active;
            self.oversized[slot] = is_oversized;
            return Some(prev);
        }

        let slot = self.ids.len();
        self.ids.push(desc.id);
        self.cells.push(desc.cell);
        self.locals.push(desc.local);
        self.worlds.push(shape_world);
        self.inverses.push(inverse);
        self.colliders.push(desc.collider);
        self.bounds.push(bounds);
        self.faces.push(face);
        self.active.push(desc.active);
        self.oversized.push(is_oversized);
        self.id_to_slot.insert(desc.id, slot);
        None
    }

    /// O(1) swap-remove by entity ID. Returns `(cell, was_oversized)` if present.
    pub fn remove(&mut self, id: Id) -> Option<(CellCoord, bool)> {
        let slot = self.id_to_slot.remove(&id)?;
        let cell = self.cells[slot];
        let was_oversized = self.oversized[slot];
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.cells.swap_remove(slot);
        self.locals.swap_remove(slot);
        self.worlds.swap_remove(slot);
        self.inverses.swap_remove(slot);
        self.colliders.swap_remove(slot);
        self.bounds.swap_remove(slot);
        self.faces.swap_remove(slot);
        self.active.swap_remove(slot);
        self.oversized.swap_remove(slot);
        if slot < last {
            let moved_id = self.ids[slot];
            self.id_to_slot.insert(moved_id, slot);
        }
        Some((cell, was_oversized))
    }

    /// Remove every static box owned by `cell`. Returns `(removed_count, touched_oversized)`.
    pub fn remove_cell(&mut self, cell: CellCoord) -> (usize, bool) {
        let mut removed = 0usize;
        let mut touched_oversized = false;
        let mut i = 0;
        while i < self.ids.len() {
            if self.cells[i] == cell {
                let id = self.ids[i];
                if let Some((_, was_over)) = self.remove(id) {
                    removed += 1;
                    touched_oversized |= was_over;
                }
            } else {
                i += 1;
            }
        }
        (removed, touched_oversized)
    }

    /// Shift all static box transforms, bounds, and support faces in-place during floating-origin rebase.
    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        let translate = Mat4::from_translation(delta);
        let walkable = crate::config::simulation::movement().walkable_normal_y;
        for i in 0..self.ids.len() {
            self.locals[i] = translate * self.locals[i];
            self.worlds[i] = translate * self.worlds[i];
            self.inverses[i] = if self.worlds[i].determinant().abs() > 1e-12 {
                self.worlds[i].inverse()
            } else {
                Mat4::IDENTITY
            };
            self.bounds[i].lo += delta;
            self.bounds[i].hi += delta;
            self.faces[i] = SupportFace::from_box(self.ids[i], self.worlds[i], walkable);
        }
    }
}

/// Dense SoA container for streamed terrain heightfield tiles (heights shared zero-copy via `Arc<[f32]>`).
#[derive(Default)]
pub struct TerrainTileSoA {
    pub ids: Vec<Id>,
    pub cells: Vec<CellCoord>,
    pub worlds: Vec<Mat4>,
    pub fields: Vec<HeightField>,
    pub local_bounds: Vec<Bounds>,
    pub world_bounds: Vec<Bounds>,
    pub active: Vec<bool>,
    pub(crate) id_to_slot: IdMap<usize>,
}

impl TerrainTileSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn upsert(&mut self, desc: TerrainTileDesc) -> Option<CellCoord> {
        let local_bounds = desc.field.local_bounds();
        let world_bounds = local_bounds.transformed(desc.world);
        if let Some(&slot) = self.id_to_slot.get(&desc.id) {
            let prev = self.cells[slot];
            self.cells[slot] = desc.cell;
            self.worlds[slot] = desc.world;
            self.fields[slot] = desc.field;
            self.local_bounds[slot] = local_bounds;
            self.world_bounds[slot] = world_bounds;
            self.active[slot] = desc.active;
            return Some(prev);
        }
        let slot = self.ids.len();
        self.ids.push(desc.id);
        self.cells.push(desc.cell);
        self.worlds.push(desc.world);
        self.fields.push(desc.field);
        self.local_bounds.push(local_bounds);
        self.world_bounds.push(world_bounds);
        self.active.push(desc.active);
        self.id_to_slot.insert(desc.id, slot);
        None
    }

    pub fn remove(&mut self, id: Id) -> Option<CellCoord> {
        let slot = self.id_to_slot.remove(&id)?;
        let cell = self.cells[slot];
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.cells.swap_remove(slot);
        self.worlds.swap_remove(slot);
        self.fields.swap_remove(slot);
        self.local_bounds.swap_remove(slot);
        self.world_bounds.swap_remove(slot);
        self.active.swap_remove(slot);
        if slot < last {
            let moved_id = self.ids[slot];
            self.id_to_slot.insert(moved_id, slot);
        }
        Some(cell)
    }

    pub fn remove_cell(&mut self, cell: CellCoord) -> usize {
        let mut removed = 0usize;
        let mut i = 0;
        while i < self.ids.len() {
            if self.cells[i] == cell {
                let id = self.ids[i];
                if self.remove(id).is_some() {
                    removed += 1;
                }
            } else {
                i += 1;
            }
        }
        removed
    }

    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        let translate = Mat4::from_translation(delta);
        for i in 0..self.ids.len() {
            self.worlds[i] = translate * self.worlds[i];
            self.world_bounds[i].lo += delta;
            self.world_bounds[i].hi += delta;
        }
    }
}

/// Dense SoA container for spatial gravity volumes (`BoxSurface::Sensor` + `GravityVolume`).
#[derive(Default)]
pub struct GravityVolumeSoA {
    pub ids: Vec<Id>,
    pub cells: Vec<CellCoord>,
    pub worlds: Vec<Mat4>,
    pub inverses: Vec<Mat4>,
    pub colliders: Vec<BoxCollider>,
    pub bounds: Vec<Bounds>,
    pub volumes: Vec<GravityVolume>,
    pub active: Vec<bool>,
    pub(crate) id_to_slot: IdMap<usize>,
}

impl GravityVolumeSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn upsert(&mut self, desc: GravityVolumeDesc) -> Option<CellCoord> {
        let shape_world = desc.collider.box_transform(desc.world);
        let bounds = Bounds::for_box(shape_world);
        let inverse = if shape_world.determinant().abs() > 1e-12 {
            shape_world.inverse()
        } else {
            Mat4::IDENTITY
        };
        if let Some(&slot) = self.id_to_slot.get(&desc.id) {
            let prev = self.cells[slot];
            self.cells[slot] = desc.cell;
            self.worlds[slot] = shape_world;
            self.inverses[slot] = inverse;
            self.colliders[slot] = desc.collider;
            self.bounds[slot] = bounds;
            self.volumes[slot] = desc.volume;
            self.active[slot] = desc.active;
            return Some(prev);
        }
        let slot = self.ids.len();
        self.ids.push(desc.id);
        self.cells.push(desc.cell);
        self.worlds.push(shape_world);
        self.inverses.push(inverse);
        self.colliders.push(desc.collider);
        self.bounds.push(bounds);
        self.volumes.push(desc.volume);
        self.active.push(desc.active);
        self.id_to_slot.insert(desc.id, slot);
        None
    }

    pub fn remove(&mut self, id: Id) -> Option<CellCoord> {
        let slot = self.id_to_slot.remove(&id)?;
        let cell = self.cells[slot];
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.cells.swap_remove(slot);
        self.worlds.swap_remove(slot);
        self.inverses.swap_remove(slot);
        self.colliders.swap_remove(slot);
        self.bounds.swap_remove(slot);
        self.volumes.swap_remove(slot);
        self.active.swap_remove(slot);
        if slot < last {
            let moved_id = self.ids[slot];
            self.id_to_slot.insert(moved_id, slot);
        }
        Some(cell)
    }

    pub fn remove_cell(&mut self, cell: CellCoord) -> usize {
        let mut removed = 0usize;
        let mut i = 0;
        while i < self.ids.len() {
            if self.cells[i] == cell {
                let id = self.ids[i];
                if self.remove(id).is_some() {
                    removed += 1;
                }
            } else {
                i += 1;
            }
        }
        removed
    }

    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        let translate = Mat4::from_translation(delta);
        for i in 0..self.ids.len() {
            self.worlds[i] = translate * self.worlds[i];
            self.inverses[i] = if self.worlds[i].determinant().abs() > 1e-12 {
                self.worlds[i].inverse()
            } else {
                Mat4::IDENTITY
            };
            self.bounds[i].lo += delta;
            self.bounds[i].hi += delta;
        }
    }

    /// Sample the highest-priority gravity volume overlapping `point` directly from SoA arrays
    /// (zero ECS/World hash lookups).
    pub fn sample_point(&self, point: Vec3, base_gravity: Vec3) -> GravitySample {
        let mut best: Option<(i32, Id, GravityVolume)> = None;
        for i in 0..self.ids.len() {
            if !self.active[i] {
                continue;
            }
            let b = self.bounds[i];
            if !(point.cmpge(b.lo).all() && point.cmple(b.hi).all()) {
                continue;
            }
            let local = self.inverses[i].transform_point3(point);
            if local.x.abs() <= 0.5 && local.y.abs() <= 0.5 && local.z.abs() <= 0.5 {
                let vol = self.volumes[i];
                let id = self.ids[i];
                let better = best.is_none_or(|(prio, bid, _)| {
                    vol.priority > prio || (vol.priority == prio && id < bid)
                });
                if better {
                    best = Some((vol.priority, id, vol));
                }
            }
        }
        resolve_gravity_winner(best, base_gravity)
    }

    /// Sample the highest-priority gravity volume overlapping a character capsule directly from SoA.
    pub fn sample_capsule(
        &self,
        sole: Vec3,
        capsule: Capsule,
        base_gravity: Vec3,
    ) -> GravitySample {
        let r = Vec3::new(capsule.radius, 0.0, capsule.radius);
        let cap_bounds = Bounds {
            lo: sole - r,
            hi: sole + r + Vec3::Y * capsule.height,
        };
        let mut best: Option<(i32, Id, GravityVolume)> = None;
        for i in 0..self.ids.len() {
            if !self.active[i]
                || self.colliders[i].layers & capsule.mask == 0
                || !self.bounds[i].overlaps(cap_bounds)
            {
                continue;
            }
            if crate::physics::depenetrate_capsule(capsule, sole, self.worlds[i]).is_some() {
                let vol = self.volumes[i];
                let id = self.ids[i];
                let better = best.is_none_or(|(prio, bid, _)| {
                    vol.priority > prio || (vol.priority == prio && id < bid)
                });
                if better {
                    best = Some((vol.priority, id, vol));
                }
            }
        }
        resolve_gravity_winner(best, base_gravity)
    }
}

fn resolve_gravity_winner(
    winner: Option<(i32, Id, GravityVolume)>,
    base_gravity: Vec3,
) -> GravitySample {
    if let Some((_, id, vol)) = winner {
        let acceleration = vol
            .gravity_override
            .unwrap_or(base_gravity * vol.gravity_scale);
        let base_mag = base_gravity.length();
        let gravity_scale = if let Some(override_g) = vol.gravity_override {
            if base_mag > 1e-5 {
                override_g.length() / base_mag
            } else {
                vol.gravity_scale
            }
        } else {
            vol.gravity_scale
        };
        GravitySample {
            acceleration,
            gravity_scale,
            air_drag: vol.air_drag,
            air_control_override: vol.air_control_override,
            jump_impulse_scale: vol.jump_impulse_scale,
            volume: Some(id),
        }
    } else {
        GravitySample::baseline(base_gravity)
    }
}

/// Dense SoA container for kinematic turntable platforms.
#[derive(Default)]
pub struct TurntableSoA {
    pub ids: Vec<Id>,
    pub cells: Vec<CellCoord>,
    pub rates: Vec<f32>,
    pub locals: Vec<Mat4>,
    pub prev_locals: Vec<Mat4>,
    pub parent_worlds: Vec<Mat4>,
    pub worlds: Vec<Mat4>,
    pub prev_worlds: Vec<Mat4>,
    pub colliders: Vec<Option<BoxCollider>>,
    pub active: Vec<bool>,
    pub(crate) id_to_slot: IdMap<usize>,
}

impl TurntableSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn upsert(&mut self, desc: TurntableDesc) {
        let world = desc.parent_world * desc.local;
        if let Some(&slot) = self.id_to_slot.get(&desc.id) {
            self.cells[slot] = desc.cell;
            self.rates[slot] = desc.rate;
            self.prev_locals[slot] = self.locals[slot];
            self.locals[slot] = desc.local;
            self.parent_worlds[slot] = desc.parent_world;
            self.prev_worlds[slot] = self.worlds[slot];
            self.worlds[slot] = world;
            self.colliders[slot] = desc.collider;
            self.active[slot] = desc.active;
            return;
        }
        let slot = self.ids.len();
        self.ids.push(desc.id);
        self.cells.push(desc.cell);
        self.rates.push(desc.rate);
        self.locals.push(desc.local);
        self.prev_locals.push(desc.local);
        self.parent_worlds.push(desc.parent_world);
        self.worlds.push(world);
        self.prev_worlds.push(world);
        self.colliders.push(desc.collider);
        self.active.push(desc.active);
        self.id_to_slot.insert(desc.id, slot);
    }

    pub fn remove(&mut self, id: Id) -> bool {
        let Some(slot) = self.id_to_slot.remove(&id) else {
            return false;
        };
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.cells.swap_remove(slot);
        self.rates.swap_remove(slot);
        self.locals.swap_remove(slot);
        self.prev_locals.swap_remove(slot);
        self.parent_worlds.swap_remove(slot);
        self.worlds.swap_remove(slot);
        self.prev_worlds.swap_remove(slot);
        self.colliders.swap_remove(slot);
        self.active.swap_remove(slot);
        if slot < last {
            let moved_id = self.ids[slot];
            self.id_to_slot.insert(moved_id, slot);
        }
        true
    }

    pub fn remove_cell(&mut self, cell: CellCoord) -> usize {
        let mut removed = 0;
        let mut i = 0;
        while i < self.ids.len() {
            if self.cells[i] == cell {
                let id = self.ids[i];
                if self.remove(id) {
                    removed += 1;
                }
            } else {
                i += 1;
            }
        }
        removed
    }

    /// Advance all active turntables by `dt` directly in contiguous SoA memory.
    pub fn step(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        for i in 0..self.ids.len() {
            self.prev_locals[i] = self.locals[i];
            self.prev_worlds[i] = self.worlds[i];
            if !self.active[i] {
                continue;
            }
            let rate = self.rates[i];
            if !rate.is_finite() || rate == 0.0 {
                continue;
            }
            let (s, r, t) = self.locals[i].to_scale_rotation_translation();
            let next_r = (Quat::from_rotation_y(rate * dt) * r).normalize();
            self.locals[i] = Mat4::from_scale_rotation_translation(s, next_r, t);
            self.worlds[i] = self.parent_worlds[i] * self.locals[i];
        }
    }

    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        let translate = Mat4::from_translation(delta);
        for i in 0..self.ids.len() {
            self.locals[i] = translate * self.locals[i];
            self.prev_locals[i] = translate * self.prev_locals[i];
            self.worlds[i] = translate * self.worlds[i];
            self.prev_worlds[i] = translate * self.prev_worlds[i];
        }
    }
}

/// Dense SoA container for spring-loaded platforms.
#[derive(Default)]
pub struct SpringSoA {
    pub ids: Vec<Id>,
    pub cells: Vec<CellCoord>,
    pub springs: Vec<Spring>,
    pub before_springs: Vec<Spring>,
    pub locals: Vec<Mat4>,
    pub prev_locals: Vec<Mat4>,
    pub parent_worlds: Vec<Mat4>,
    pub worlds: Vec<Mat4>,
    pub prev_worlds: Vec<Mat4>,
    pub colliders: Vec<Option<BoxCollider>>,
    pub predicted_y: Vec<f32>,
    pub active: Vec<bool>,
    pub(crate) id_to_slot: IdMap<usize>,
}

impl SpringSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn upsert(&mut self, desc: SpringDesc) {
        let world = desc.parent_world * desc.local;
        let y = desc.local.w_axis.y;
        if let Some(&slot) = self.id_to_slot.get(&desc.id) {
            self.cells[slot] = desc.cell;
            self.springs[slot] = desc.spring;
            self.before_springs[slot] = desc.spring;
            self.prev_locals[slot] = self.locals[slot];
            self.locals[slot] = desc.local;
            self.parent_worlds[slot] = desc.parent_world;
            self.prev_worlds[slot] = self.worlds[slot];
            self.worlds[slot] = world;
            self.colliders[slot] = desc.collider;
            self.predicted_y[slot] = y;
            self.active[slot] = desc.active;
            return;
        }
        let slot = self.ids.len();
        self.ids.push(desc.id);
        self.cells.push(desc.cell);
        self.springs.push(desc.spring);
        self.before_springs.push(desc.spring);
        self.locals.push(desc.local);
        self.prev_locals.push(desc.local);
        self.parent_worlds.push(desc.parent_world);
        self.worlds.push(world);
        self.prev_worlds.push(world);
        self.colliders.push(desc.collider);
        self.predicted_y.push(y);
        self.active.push(desc.active);
        self.id_to_slot.insert(desc.id, slot);
    }

    pub fn remove(&mut self, id: Id) -> bool {
        let Some(slot) = self.id_to_slot.remove(&id) else {
            return false;
        };
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.cells.swap_remove(slot);
        self.springs.swap_remove(slot);
        self.before_springs.swap_remove(slot);
        self.locals.swap_remove(slot);
        self.prev_locals.swap_remove(slot);
        self.parent_worlds.swap_remove(slot);
        self.worlds.swap_remove(slot);
        self.prev_worlds.swap_remove(slot);
        self.colliders.swap_remove(slot);
        self.predicted_y.swap_remove(slot);
        self.active.swap_remove(slot);
        if slot < last {
            let moved_id = self.ids[slot];
            self.id_to_slot.insert(moved_id, slot);
        }
        true
    }

    pub fn remove_cell(&mut self, cell: CellCoord) -> usize {
        let mut removed = 0;
        let mut i = 0;
        while i < self.ids.len() {
            if self.cells[i] == cell {
                let id = self.ids[i];
                if self.remove(id) {
                    removed += 1;
                }
            } else {
                i += 1;
            }
        }
        removed
    }

    /// Predict free spring-damper ODE motion for this substep.
    pub fn predict(&mut self, dt: f32) {
        for i in 0..self.ids.len() {
            self.prev_locals[i] = self.locals[i];
            self.prev_worlds[i] = self.worlds[i];
            self.before_springs[i] = self.springs[i];
            if self.active[i] && dt > 0.0 {
                self.springs[i].advance(&mut self.locals[i], dt);
            }
            self.predicted_y[i] = self.locals[i].w_axis.y;
            self.worlds[i] = self.parent_worlds[i] * self.locals[i];
        }
    }

    /// Query `(velocity_y, inverse_mass)` of a spring plate by entity ID in O(1).
    #[inline]
    pub fn velocity_and_inv_mass(&self, id: Id) -> Option<(f32, f32)> {
        let &slot = self.id_to_slot.get(&id)?;
        if !self.active[slot] {
            return None;
        }
        Some((self.springs[slot].velocity, 1.0 / self.springs[slot].mass))
    }

    /// Apply a vertical impulse to a spring plate in O(1), advancing its position within travel bounds.
    pub fn apply_impulse(&mut self, id: Id, impulse_y: f32, dt: f32) {
        let Some(&slot) = self.id_to_slot.get(&id) else {
            return;
        };
        if !self.active[slot] || impulse_y == 0.0 {
            return;
        }
        let s = &mut self.springs[slot];
        let inv_mass = 1.0 / s.mass;
        s.velocity += impulse_y * inv_mass;
        let next_y = s.clamp_height(self.locals[slot].w_axis.y + impulse_y * inv_mass * dt);
        self.locals[slot].w_axis.y = next_y;
        self.worlds[slot] = self.parent_worlds[slot] * self.locals[slot];
    }

    /// Vertical delta between the predicted spring height and post-impulse settled height.
    #[inline]
    pub fn snap_delta(&self, id: Id) -> f32 {
        let Some(&slot) = self.id_to_slot.get(&id) else {
            return 0.0;
        };
        if !self.active[slot] {
            return 0.0;
        }
        self.locals[slot].w_axis.y - self.predicted_y[slot]
    }

    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        let translate = Mat4::from_translation(delta);
        for i in 0..self.ids.len() {
            self.springs[i].rest_y -= shift.y;
            self.before_springs[i].rest_y -= shift.y;
            self.predicted_y[i] -= shift.y;
            self.locals[i] = translate * self.locals[i];
            self.prev_locals[i] = translate * self.prev_locals[i];
            self.worlds[i] = translate * self.worlds[i];
            self.prev_worlds[i] = translate * self.prev_worlds[i];
        }
    }
}

/// Cached accumulated impulses for a persistent contact pair `(a < b)` used to warm-start
/// sequential impulse iterations (Unreal Chaos persistent manifold warm-starting).
#[derive(Clone, Copy, Debug)]
pub struct WarmContactEntry {
    pub points: [Vec3; 4],
    pub jn: [f32; 4],
    pub jt: [Vec3; 4],
    pub count: usize,
    pub last_tick: u64,
}

/// Persistent warm-start cache keyed by canonical ordered `(min_id, max_id)` pair.
#[derive(Default)]
pub struct WarmContactCache {
    pub pairs: HashMap<(Id, Id), WarmContactEntry>,
}

impl WarmContactCache {
    #[inline]
    pub fn key(a: Id, b: Id) -> (Id, Id) {
        if a < b { (a, b) } else { (b, a) }
    }

    /// Remove stale contact pairs not refreshed within the last 2 physics ticks.
    pub fn prune(&mut self, current_tick: u64) {
        self.pairs
            .retain(|_, entry| current_tick.saturating_sub(entry.last_tick) <= 2);
    }

    /// Shift cached world contact points in-place during floating-origin rebase.
    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        for entry in self.pairs.values_mut() {
            for p in &mut entry.points[..entry.count] {
                *p += delta;
            }
        }
    }

    /// Remove any pair involving a removed entity.
    pub fn remove_entity(&mut self, id: Id) {
        self.pairs.retain(|&(a, b), _| a != id && b != id);
    }
}

/// Dense Chaos-style SoA container (`TPBDRigidParticles` equivalent) for simulated dynamic rigid bodies.
#[derive(Default)]
pub struct DynamicRigidSoA {
    pub ids: Vec<Id>,
    pub cells: Vec<CellCoord>,
    pub positions: Vec<Vec3>,
    pub prev_positions: Vec<Vec3>,
    pub orientations: Vec<Quat>,
    pub prev_orientations: Vec<Quat>,
    pub scales: Vec<Vec3>,
    pub parent_worlds: Vec<Mat4>,
    pub masses: Vec<f32>,
    pub inv_masses: Vec<f32>,
    pub linear_velocities: Vec<Vec3>,
    pub target_velocities: Vec<Vec3>,
    pub accelerations: Vec<Vec3>,
    pub restitutions: Vec<f32>,
    pub supports: Vec<Option<Id>>,
    pub angular: Vec<Option<AngularBody>>,
    pub colliders: Vec<Option<BoxCollider>>,
    pub capsules: Vec<Option<Capsule>>,
    pub bounds: Vec<Bounds>,
    pub controls: Vec<Option<RigidControlDesc>>,
    pub gravity_scales: Vec<f32>,
    pub sleep_frames: Vec<u16>,
    pub sleeping: Vec<bool>,
    pub active: Vec<bool>,
    pub contact_ready: Vec<bool>,
    pub(crate) id_to_slot: IdMap<usize>,
    pub warm_contacts: WarmContactCache,
}

impl DynamicRigidSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn sleeping_count(&self) -> usize {
        self.sleeping.iter().filter(|&&s| s).count()
    }

    #[inline]
    pub fn local_mat(&self, slot: usize) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scales[slot],
            self.orientations[slot],
            self.positions[slot],
        )
    }

    #[inline]
    pub fn prev_local_mat(&self, slot: usize) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scales[slot],
            self.prev_orientations[slot],
            self.prev_positions[slot],
        )
    }

    #[inline]
    pub fn world_mat(&self, slot: usize) -> Mat4 {
        self.parent_worlds[slot] * self.local_mat(slot)
    }

    pub fn compute_bounds(&self, slot: usize) -> Bounds {
        let world = self.world_mat(slot);
        if let Some(col) = self.colliders[slot] {
            Bounds::for_box(col.box_transform(world))
        } else if let Some(cap) = self.capsules[slot] {
            let sole = world.w_axis.truncate();
            let r = Vec3::new(cap.radius, 0.0, cap.radius);
            Bounds {
                lo: sole - r,
                hi: sole + r + Vec3::Y * cap.height,
            }
        } else {
            let p = world.w_axis.truncate();
            Bounds {
                lo: p - Vec3::splat(0.25),
                hi: p + Vec3::splat(0.25),
            }
        }
    }

    pub fn upsert(&mut self, desc: DynamicRigidDesc) {
        let mass = desc.mass.max(1e-4);
        let inv_mass = 1.0 / mass;
        if let Some(&slot) = self.id_to_slot.get(&desc.id) {
            self.cells[slot] = desc.cell;
            self.prev_positions[slot] = desc.position;
            self.positions[slot] = desc.position;
            self.prev_orientations[slot] = desc.orientation.normalize();
            self.orientations[slot] = desc.orientation.normalize();
            self.scales[slot] = desc.scale;
            self.parent_worlds[slot] = desc.parent_world;
            self.masses[slot] = mass;
            self.inv_masses[slot] = inv_mass;
            self.linear_velocities[slot] = desc.velocity;
            self.target_velocities[slot] = desc.target_velocity;
            self.accelerations[slot] = desc.acceleration;
            self.restitutions[slot] = desc.restitution;
            self.supports[slot] = desc.support;
            self.angular[slot] = desc.angular;
            self.colliders[slot] = desc.collider;
            self.capsules[slot] = desc.capsule;
            self.controls[slot] = desc.control;
            self.active[slot] = desc.active;
            self.contact_ready[slot] = desc.contact_ready;
            self.sleep_frames[slot] = 0;
            self.sleeping[slot] = false;
            self.bounds[slot] = self.compute_bounds(slot);
            return;
        }
        let slot = self.ids.len();
        self.ids.push(desc.id);
        self.cells.push(desc.cell);
        self.positions.push(desc.position);
        self.prev_positions.push(desc.position);
        let q = desc.orientation.normalize();
        self.orientations.push(q);
        self.prev_orientations.push(q);
        self.scales.push(desc.scale);
        self.parent_worlds.push(desc.parent_world);
        self.masses.push(mass);
        self.inv_masses.push(inv_mass);
        self.linear_velocities.push(desc.velocity);
        self.target_velocities.push(desc.target_velocity);
        self.accelerations.push(desc.acceleration);
        self.restitutions.push(desc.restitution);
        self.supports.push(desc.support);
        self.angular.push(desc.angular);
        self.colliders.push(desc.collider);
        self.capsules.push(desc.capsule);
        self.bounds.push(Bounds {
            lo: desc.position,
            hi: desc.position,
        });
        self.controls.push(desc.control);
        self.gravity_scales.push(1.0);
        self.sleep_frames.push(0);
        self.sleeping.push(false);
        self.active.push(desc.active);
        self.contact_ready.push(desc.contact_ready);
        self.id_to_slot.insert(desc.id, slot);
        self.bounds[slot] = self.compute_bounds(slot);
    }

    pub fn remove(&mut self, id: Id) -> bool {
        let Some(slot) = self.id_to_slot.remove(&id) else {
            return false;
        };
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.cells.swap_remove(slot);
        self.positions.swap_remove(slot);
        self.prev_positions.swap_remove(slot);
        self.orientations.swap_remove(slot);
        self.prev_orientations.swap_remove(slot);
        self.scales.swap_remove(slot);
        self.parent_worlds.swap_remove(slot);
        self.masses.swap_remove(slot);
        self.inv_masses.swap_remove(slot);
        self.linear_velocities.swap_remove(slot);
        self.target_velocities.swap_remove(slot);
        self.accelerations.swap_remove(slot);
        self.restitutions.swap_remove(slot);
        self.supports.swap_remove(slot);
        self.angular.swap_remove(slot);
        self.colliders.swap_remove(slot);
        self.capsules.swap_remove(slot);
        self.bounds.swap_remove(slot);
        self.controls.swap_remove(slot);
        self.gravity_scales.swap_remove(slot);
        self.sleep_frames.swap_remove(slot);
        self.sleeping.swap_remove(slot);
        self.active.swap_remove(slot);
        self.contact_ready.swap_remove(slot);
        self.warm_contacts.remove_entity(id);
        if slot < last {
            let moved_id = self.ids[slot];
            self.id_to_slot.insert(moved_id, slot);
        }
        true
    }

    pub fn remove_cell(&mut self, cell: CellCoord, keep: &[Id]) -> usize {
        let mut removed = 0;
        let mut i = 0;
        while i < self.ids.len() {
            if self.cells[i] == cell && !keep.contains(&self.ids[i]) {
                let id = self.ids[i];
                if self.remove(id) {
                    removed += 1;
                }
            } else {
                i += 1;
            }
        }
        removed
    }

    /// Wake a single rigid body by entity ID.
    pub fn wake(&mut self, id: Id) {
        if let Some(&slot) = self.id_to_slot.get(&id) {
            self.sleeping[slot] = false;
            self.sleep_frames[slot] = 0;
        }
    }

    /// Wake every sleeping body whose world AABB overlaps `area` (e.g. when a supporting cell streams out or a body moves).
    pub fn wake_in_bounds(&mut self, area: Bounds) {
        for i in 0..self.ids.len() {
            if self.sleeping[i] && self.bounds[i].overlaps(area) {
                self.sleeping[i] = false;
                self.sleep_frames[i] = 0;
            }
        }
    }

    /// Apply a linear (+ optional eccentric angular) impulse and immediately wake the target body.
    pub fn apply_impulse(&mut self, id: Id, impulse: Vec3, world_point: Option<Vec3>) -> bool {
        let Some(&slot) = self.id_to_slot.get(&id) else {
            return false;
        };
        if !self.active[slot] || !impulse.is_finite() {
            return false;
        }
        self.sleeping[slot] = false;
        self.sleep_frames[slot] = 0;
        self.linear_velocities[slot] += impulse * self.inv_masses[slot];
        if let Some(point) = world_point {
            let world_pos = self.world_mat(slot).w_axis.truncate();
            let parent_rot = self.parent_worlds[slot]
                .to_scale_rotation_translation()
                .1
                .normalize();
            if let Some(ang) = &mut self.angular[slot] {
                let r = point - world_pos;
                ang.momentum += parent_rot.conjugate() * r.cross(impulse);
            }
        }
        true
    }

    /// Shift all dynamic bodies and cached warm contacts in-place during floating-origin rebase.
    pub fn rebase(&mut self, shift: Vec3) {
        let delta = -shift;
        for i in 0..self.ids.len() {
            self.positions[i] += delta;
            self.prev_positions[i] += delta;
            self.bounds[i].lo += delta;
            self.bounds[i].hi += delta;
        }
        self.warm_contacts.rebase(shift);
    }
}
