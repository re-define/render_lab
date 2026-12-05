//! Owned nodes use local slots in the prefab and stable IDs in a running world.
use super::*;
use crate::movement::{
    character::{
        CHARACTER_BODY, CharacterBody, PROPOSED, ProposedMotion, RESOLVED, ResolvedMotion,
    },
    linear::{LINEAR_BODY, LinearBody},
};
use std::{cell::Cell, sync::Weak};

const MEMBER_BASE: u64 = 0xc000_0000_0000_0000;
const MEMBER_MASK: u64 = 0xe000_0000_0000_0000;
/// Resolve local placement IDs in a game component before any member becomes active.
pub type PrefabReferences = fn(&mut Entity, &dyn Fn(Id) -> Id) -> Result<()>;
/// Token for an authored internal reference. Slot zero denotes the placement root.
pub const fn member_ref(slot: u8) -> Id {
    u64::MAX - slot as u64
}
pub fn placement_member(root: Id, slot: u8) -> Result<Id> {
    let key = root.checked_sub(FIRST).context("not a placement ID")?;
    ensure!(key < (1 << 53), "prefab placement key exceeds 53 bits");
    Ok(if slot == 0 {
        root
    } else {
        MEMBER_BASE | (key << 8) | u64::from(slot)
    })
}
pub(super) fn owner(id: Id) -> Option<Id> {
    (id & MEMBER_MASK == MEMBER_BASE).then(|| FIRST + ((id & !MEMBER_MASK) >> 8))
}
/// Keeps an active placement and its contact interest alive until the last lease is dropped.
#[derive(Clone, Debug)]
pub struct PlacementLease(Arc<()>);
impl Residency {
    pub fn hold_placement(&mut self, world: &World, id: Id) -> Result<PlacementLease> {
        let root = owner(id).unwrap_or(id);
        ensure!(
            world
                .regions
                .as_ref()
                .is_some_and(|i| Arc::ptr_eq(i, &self.index))
                && world.partition.live.contains_key(&root)
                && world.entities.contains_key(&id),
            "placement is not active"
        );
        if let Some(token) = self.leases.get(&root).and_then(Weak::upgrade) {
            return Ok(PlacementLease(token));
        }
        let lease = PlacementLease(Arc::new(()));
        self.leases.insert(root, Arc::downgrade(&lease.0));
        Ok(lease)
    }
}
/// A non-owning reference to one live incarnation. It expires on hibernation or deletion.
#[derive(Clone, Copy, Debug)]
pub struct WeakPlacement {
    id: Id,
    root: Id,
    birth: u64,
    slot: crate::scene::EntitySlot,
}
impl WeakPlacement {
    pub fn resolve(self, world: &World) -> Option<Id> {
        (world.partition.live.get(&self.root)?.birth == self.birth
            && world.entities.resolve_slot(self.slot) == Some(self.id))
        .then_some(self.id)
    }
}
impl World {
    pub fn register_prefab_references(&mut self, hook: PrefabReferences) {
        if !self
            .partition
            .prefab_references
            .iter()
            .any(|h| std::ptr::fn_addr_eq(*h, hook))
        {
            self.partition.prefab_references.push(hook);
        }
    }
    /// Currently active members in authored slot order, excluding the root.
    pub fn placement_members(&self, root: Id) -> impl Iterator<Item = Id> + '_ {
        self.partition
            .live
            .get(&root)
            .into_iter()
            .flat_map(|row| row.members.iter().map(|(id, _)| *id))
    }
    pub fn weak_placement(&self, id: Id) -> Option<WeakPlacement> {
        let root = owner(id).unwrap_or(id);
        let birth = self.partition.live.get(&root)?.birth;
        let slot = self.entities.slot_handle(id)?;
        Some(WeakPlacement {
            id,
            root,
            birth,
            slot,
        })
    }
    pub(in crate::scene) fn region_owned_row(&self, id: Id) -> bool {
        self.partition.live.contains_key(&owner(id).unwrap_or(id))
    }
}

/// Apply local references to built-in scene and mover components. External asset IDs pass through.
fn resolve(entity: &mut Entity, root: Id, count: usize, hooks: &[PrefabReferences]) -> Result<()> {
    let invalid = Cell::new(false);
    let map = |id: Id| {
        if id < member_ref(u8::MAX) {
            return id;
        }
        let slot = (u64::MAX - id) as u8;
        if usize::from(slot) > count {
            invalid.set(true);
            return id;
        }
        placement_member(root, slot).unwrap_or_else(|_| {
            invalid.set(true);
            id
        })
    };
    entity.parent = entity.parent.map(map);
    entity.skin_binding = entity.skin_binding.map(map);
    if let Some(g) = &mut entity.geometry_assets {
        let g = Arc::make_mut(g);
        g.source_mesh = map(g.source_mesh);
        g.shadow_mesh = g.shadow_mesh.map(map);
    }
    if let Some(i) = &mut entity.material_instance {
        i.definition = map(i.definition);
        i.parameters.texture = i.parameters.texture.map(map);
        i.parameters.emissive = i.parameters.emissive.map(map);
        i.parameters.normal = i.parameters.normal.map(map);
        if let Some(p) = &mut i.parameters.pbr_map {
            p.remap(map);
        }
    }
    if let Some(m) = &mut entity.material {
        m.texture = m.texture.map(map);
        m.surface.normal = m.surface.normal.map(map);
        m.surface.emissive = m.surface.emissive.map(map);
        if let Some(p) = &mut m.pbr_map {
            p.remap(map);
        }
        m.gi_hit.remap_textures(map);
    }
    crate::animation::playback::remap_entity_references(entity, &map)?;
    if let Some(s) = &mut entity.skin {
        for j in &mut s.joints {
            *j = map(*j);
        }
    }
    if let Some(tracks) = &mut entity.animation {
        for t in Arc::make_mut(tracks) {
            t.target = map(t.target);
        }
    }
    if let Some(i) = &mut entity.instance {
        i.mesh = map(i.mesh);
        i.material = i.material.map(map);
        i.geometry_assets = i.geometry_assets.map(map);
    }
    macro_rules! component {
        ($key:expr,$ty:ty,$body:expr) => {
            if let Some(raw) = entity.components.get($key) {
                let mut v: $ty = serde_json::from_value(raw.clone())?;
                ($body)(&mut v);
                entity
                    .components
                    .insert($key.into(), serde_json::to_value(v)?);
            }
        };
    }
    component!(CHARACTER_BODY, CharacterBody, |v: &mut CharacterBody| v
        .remap_supports(map));
    component!(LINEAR_BODY, LinearBody, |v: &mut LinearBody| v.support =
        v.support.map(map));
    component!(PROPOSED, ProposedMotion, |v: &mut ProposedMotion| v
        .remap_attachments(map));
    component!(RESOLVED, ResolvedMotion, |v: &mut ResolvedMotion| v
        .support =
        v.support.map(map));
    for hook in hooks {
        hook(entity, &map)?;
    }
    ensure!(!invalid.get(), "prefab reference points outside its group");
    Ok(())
}
type PreparedMembers = (Entity, Entity, Vec<(Id, Entity, Entity)>);
impl WorldIndex {
    /// Members are parent-first, with slots 1 through 255. An omitted parent attaches to the root.
    pub fn set_owned_members(&mut self, prototype: u32, members: Vec<Entity>) -> Result<()> {
        self.check_prefab(prototype, &members)?;
        self.prefabs.insert(prototype, members);
        Ok(())
    }
    fn check_prefab(&self, prototype: u32, members: &[Entity]) -> Result<()> {
        let p = self.shared(prototype).context("missing prefab prototype")?;
        ensure!(
            p.interactive
                && p.entity.parent.is_none()
                && !members.is_empty()
                && members.len() <= 255,
            "invalid prefab member count or simulation policy"
        );
        resolve(&mut p.entity.clone(), FIRST, members.len(), &[])?;
        for (i, m) in members.iter().enumerate() {
            ensure!(
                m.local.is_finite() && m.parent.is_none_or(|id| id >= member_ref(i as u8)),
                "prefab parent must precede its child"
            );
            resolve(&mut m.clone(), FIRST, members.len(), &[])?;
        }
        Ok(())
    }
    pub(super) fn validate_prefabs(&self) -> Result<()> {
        for (&prototype, members) in &self.prefabs {
            self.check_prefab(prototype, members)?
        }
        Ok(())
    }
    pub(super) fn prepare_group(
        &self,
        root: Id,
        prototype: u32,
        mut entity: Entity,
        mut original: Entity,
        world: &World,
    ) -> Result<PreparedMembers> {
        let Some(templates) = self.prefabs.get(&prototype) else {
            return Ok((entity, original, Vec::new()));
        };
        resolve(
            &mut entity,
            root,
            templates.len(),
            &world.partition.prefab_references,
        )?;
        resolve(
            &mut original,
            root,
            templates.len(),
            &world.partition.prefab_references,
        )?;
        let delta = world
            .region_changes
            .records
            .get(&root)
            .and_then(Option::as_ref);
        ensure!(
            entity.parent.is_none(),
            "placement root cannot have a parent"
        );
        let template_shift = self
            .shared(prototype)
            .context("missing prefab prototype")?
            .entity
            .local
            .w_axis
            .truncate()
            - original.local.w_axis.truncate();
        let saved_shift = delta.map_or(template_shift, |d| {
            cell_offset(world.region_origin, d.origin)
        });
        origin::shift_track_keys(&mut original, template_shift, |id| id == root);
        origin::shift_track_keys(&mut entity, saved_shift, |id| id == root);
        let mut members = Vec::with_capacity(templates.len());
        for (i, template) in templates.iter().enumerate() {
            let slot = (i + 1) as u8;
            let id = placement_member(root, slot)?;
            ensure!(
                !world.entities.contains_key(&id),
                "prefab member ID already active"
            );
            let mut baseline = template.clone();
            resolve(
                &mut baseline,
                root,
                templates.len(),
                &world.partition.prefab_references,
            )?;
            baseline.parent.get_or_insert(root);
            origin::shift_track_keys(&mut baseline, template_shift, |id| id == root);
            let state = if let Some(saved) = delta.and_then(|d| d.members.get(&slot)) {
                let mut e = saved.clone();
                origin::shift_track_keys(&mut e, saved_shift, |id| id == root);
                e
            } else {
                baseline.clone()
            };
            ensure!(
                state.parent == baseline.parent && state.local.is_finite(),
                "invalid saved prefab member"
            );
            members.push((id, state, baseline));
        }
        let lookup = |id: Id| {
            if id == root {
                Some(&entity)
            } else if owner(id) == Some(root) {
                (id as u8)
                    .checked_sub(1)
                    .and_then(|n| members.get(usize::from(n)))
                    .map(|(_, state, _)| state)
            } else {
                world.entities.get(&id)
            }
        };
        for e in std::iter::once(&entity).chain(members.iter().map(|(_, state, _)| state)) {
            if let Some(i) = &e.instance {
                ensure!(
                    lookup(i.mesh).is_some_and(|e| e.mesh.is_some())
                        && i.material
                            .is_none_or(|id| lookup(id).is_some_and(Entity::has_material))
                        && i.geometry_assets.is_none_or(
                            |id| lookup(id).is_some_and(|e| e.geometry_assets.is_some())
                        ),
                    "prefab instance dependency unavailable"
                );
            }
            ensure!(
                e.skin_binding
                    .is_none_or(|id| lookup(id).is_some_and(|e| e.skin.is_some()))
                    && e.skin
                        .as_ref()
                        .is_none_or(|s| s.joints.iter().all(|&id| lookup(id).is_some()))
                    && e.animation
                        .as_ref()
                        .is_none_or(|ts| ts.iter().all(|t| lookup(t.target).is_some())),
                "prefab animation dependency unavailable"
            );
        }
        Ok((entity, original, members))
    }
}
pub(super) fn checkpoint(world: &World, members: &[(Id, Entity)]) -> Result<BTreeMap<u8, Entity>> {
    let mut saved = BTreeMap::new();
    for (id, baseline) in members {
        let e = world
            .entities
            .get(id)
            .context("owned member removed outside placement lifecycle")?;
        ensure!(
            e.parent == baseline.parent,
            "owned member reparented outside prefab"
        );
        if !unchanged_with_pool(*id, e, baseline, &world.entities.pool)? {
            let state = world
                .entities
                .export_entity(*id)?
                .context("owned member removed outside placement lifecycle")?;
            saved.insert(*id as u8, state);
        }
    }
    Ok(saved)
}
