//! General-purpose humanoid skeleton binding, TRS sparse forward kinematics, and analytic Two-Bone / Twist-preserving IK.
use super::pose::TransformTRS;
use crate::scene::{Entities, Id, PoseLayout};
use anyhow::{Context, Result, ensure};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Source-parent -> destination-parent and destination-joint -> source-joint bind-space rotation adapters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelBasis {
    pub parent: Quat,
    pub joint: Quat,
}

impl Default for ChannelBasis {
    fn default() -> Self {
        Self {
            parent: Quat::IDENTITY,
            joint: Quat::IDENTITY,
        }
    }
}

/// Palm contact frame expressed in wrist local coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PalmMarker {
    pub offset: Vec3,
    pub fingers: Vec3,
    pub normal: Vec3,
}

impl Default for PalmMarker {
    fn default() -> Self {
        Self {
            offset: Vec3::ZERO,
            fingers: Vec3::Y,
            normal: Vec3::Z,
        }
    }
}

impl PalmMarker {
    pub fn frame(&self) -> Result<Mat3> {
        let fingers = self
            .fingers
            .try_normalize()
            .context("invalid palm direction")?;
        let tangent = fingers
            .cross(self.normal)
            .try_normalize()
            .context("invalid palm contact normal")?;
        ensure!(self.offset.is_finite(), "invalid palm offset");
        Ok(Mat3::from_cols(tangent, fingers, tangent.cross(fingers)))
    }
}

/// General humanoid channel mapping supporting arbitrary bone counts (`>= 12`, not hardcoded to 21) and optional second arm/fingertip/palm markers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigMap {
    pub pelvis: usize,
    pub right_leg: [usize; 4],
    pub left_leg: [usize; 4],
    pub reach_arm: [usize; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_arm: Option<[usize; 3]>,
    #[serde(default)]
    pub fingertip_name: String,
    #[serde(default)]
    pub fingertip_offset: Vec3,
    #[serde(default)]
    pub palm: PalmMarker,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub basis: Vec<ChannelBasis>,
}

impl RigMap {
    pub fn validate(&self, count: usize) -> Result<()> {
        ensure!(count > 0, "rig requires at least one bone channel");
        self.palm.frame()?;
        let mut assigned = BTreeSet::new();
        let channels = std::iter::once(self.pelvis)
            .chain(self.right_leg)
            .chain(self.left_leg)
            .chain(self.reach_arm)
            .chain(self.secondary_arm.into_iter().flatten());
        ensure!(
            channels
                .into_iter()
                .all(|slot| slot < count && assigned.insert(slot)),
            "invalid or overlapping semantic channels"
        );
        ensure!(
            self.fingertip_offset.is_finite()
                && (self.basis.is_empty()
                    || self.basis.len() == count
                        && self
                            .basis
                            .iter()
                            .all(|b| b.parent.is_normalized() && b.joint.is_normalized())),
            "invalid skeleton bind-space correction"
        );
        Ok(())
    }

    #[inline]
    pub fn rotation(&self, channel: usize, q: Quat) -> Quat {
        self.basis
            .get(channel)
            .map_or(q, |b| (b.parent * q * b.joint).normalize())
    }

    #[inline]
    pub fn hip_offset(&self, delta: Vec3) -> Vec3 {
        self.basis
            .get(self.pelvis)
            .map_or(delta, |b| b.parent * delta)
    }
}

/// Optional explicit fingertip entity override below the primary wrist.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FingerOverride {
    pub joint: Id,
    pub offset: Vec3,
}

/// Build parent -> children adjacency once when binding one or more rigs in `entities`.
pub fn children_map(entities: &Entities) -> BTreeMap<Id, Vec<Id>> {
    let mut out = BTreeMap::<Id, Vec<Id>>::new();
    for (&id, e) in entities {
        if let Some(parent) = e.parent {
            out.entry(parent).or_default().push(id);
        }
    }
    out
}

/// General non-humanoid skeleton hierarchy in topological parent-before-child order.
/// Separates generic FK/skinning hierarchy data from optional [`HumanoidSemantics`].
#[derive(Clone, Debug)]
pub struct SkeletonRig {
    pub ids: Vec<Id>,
    pub parents: Vec<Option<usize>>,
    pub descendants: Vec<Vec<usize>>,
    pub published_joints: PoseLayout,
    pub has_non_uniform_scale: bool,
}

impl SkeletonRig {
    pub fn from_hierarchy(ids: Vec<Id>, parents: Vec<Option<usize>>) -> Result<Self> {
        ensure!(
            !ids.is_empty() && ids.len() == parents.len(),
            "skeleton rig requires matching non-empty ids and parents"
        );
        for (i, parent) in parents.iter().enumerate() {
            if let Some(p) = *parent {
                ensure!(p < i, "skeleton parents must precede children");
            }
        }
        let mut descendants = vec![Vec::new(); ids.len()];
        for i in (0..ids.len()).rev() {
            descendants[i].push(i);
            if let Some(p) = parents[i] {
                let child = descendants[i].clone();
                descendants[p].extend(child);
            }
        }
        let published_joints = PoseLayout::new(ids.clone())?;
        Ok(Self {
            ids,
            parents,
            descendants,
            published_joints,
            has_non_uniform_scale: false,
        })
    }
}

/// Optional humanoid landmark indices layered over a general [`SkeletonRig`].
#[derive(Clone, Copy, Debug)]
pub struct HumanoidSemantics {
    pub hip: usize,
    pub legs: [[usize; 4]; 2],
    pub arm: [usize; 3],
    pub secondary_arm: Option<[usize; 3]>,
    pub finger: usize,
    pub fingertip: Vec3,
    pub palm_offset: Vec3,
    pub palm_frame: Mat3,
}

/// General humanoid rig bound to an ECS hierarchy in topological parent-before-child order.
pub struct HumanoidRig {
    pub ids: Vec<Id>,
    pub parents: Vec<Option<usize>>,
    pub descendants: Vec<Vec<usize>>,
    pub hip: usize,
    pub legs: [[usize; 4]; 2],
    pub arm: [usize; 3],
    pub secondary_arm: Option<[usize; 3]>,
    pub finger: usize,
    pub corrected: Vec<usize>,
    pub published_joints: PoseLayout,
    /// Motion bank channel -> slot in `corrected`.
    pub source_slots: Vec<usize>,
    pub source_for_joint: Vec<Option<usize>>,
    pub fingertip: Vec3,
    pub palm_offset: Vec3,
    pub palm_frame: Mat3,
    has_non_uniform_scale: bool,
}

impl HumanoidRig {
    pub fn skeleton(&self) -> SkeletonRig {
        SkeletonRig {
            ids: self.ids.clone(),
            parents: self.parents.clone(),
            descendants: self.descendants.clone(),
            published_joints: self.published_joints.clone(),
            has_non_uniform_scale: self.has_non_uniform_scale,
        }
    }

    pub fn semantics(&self) -> HumanoidSemantics {
        HumanoidSemantics {
            hip: self.hip,
            legs: self.legs,
            arm: self.arm,
            secondary_arm: self.secondary_arm,
            finger: self.finger,
            fingertip: self.fingertip,
            palm_offset: self.palm_offset,
            palm_frame: self.palm_frame,
        }
    }
}

impl HumanoidRig {
    pub fn bind(
        entities: &Entities,
        actor: Id,
        bones: &[Id],
        semantics: &RigMap,
        marker: Option<&FingerOverride>,
        children: &BTreeMap<Id, Vec<Id>>,
    ) -> Result<Self> {
        semantics.validate(bones.len())?;
        let mut ids = Vec::new();
        let mut parents = Vec::new();
        let mut indices = BTreeMap::new();
        let mut has_non_uniform_scale = false;
        let mut joint = |id: Id| -> Result<usize> {
            let mut chain = vec![id];
            while *chain.last().unwrap() != actor {
                let parent = entities
                    .get(chain.last().unwrap())
                    .context("missing motion bone")?
                    .parent
                    .context("contact joint outside actor")?;
                ensure!(!chain.contains(&parent), "cyclic contact hierarchy");
                chain.push(parent);
            }
            for id in chain.into_iter().rev() {
                if !indices.contains_key(&id) {
                    let parent = if id == actor {
                        None
                    } else {
                        let p = entities[&id].parent.context("missing rig parent")?;
                        Some(*indices.get(&p).context("unbound rig parent")?)
                    };
                    let trs = TransformTRS::from_mat4(entities[&id].local);
                    has_non_uniform_scale |= !trs.has_uniform_scale();
                    parents.push(parent);
                    indices.insert(id, ids.len());
                    ids.push(id);
                }
            }
            Ok(indices[&id])
        };

        let hip = joint(bones[semantics.pelvis])?;
        let mut legs = [[0; 4]; 2];
        for (chain, slots) in legs
            .iter_mut()
            .zip([semantics.right_leg, semantics.left_leg])
        {
            for (out, slot) in chain.iter_mut().zip(slots) {
                *out = joint(bones[slot])?;
            }
        }
        let mut arm = [0; 3];
        for (out, slot) in arm.iter_mut().zip(semantics.reach_arm) {
            *out = joint(bones[slot])?;
        }
        let secondary_arm = if let Some(sec_slots) = semantics.secondary_arm {
            let mut sec = [0; 3];
            for (out, slot) in sec.iter_mut().zip(sec_slots) {
                *out = joint(bones[slot])?;
            }
            Some(sec)
        } else {
            None
        };

        let wrist = bones[semantics.reach_arm[2]];
        let finger = if marker.is_none() && semantics.fingertip_name.is_empty() {
            arm[2]
        } else {
            let mut subtree = vec![wrist];
            let mut candidates = Vec::new();
            while let Some(id) = subtree.pop() {
                if marker.map_or_else(
                    || entities[&id].name == semantics.fingertip_name,
                    |m| id == m.joint,
                ) {
                    candidates.push(id);
                }
                if let Some(next) = children.get(&id) {
                    subtree.extend_from_slice(next);
                }
            }
            if candidates.is_empty() && marker.is_none() {
                arm[2]
            } else {
                ensure!(
                    candidates.len() == 1,
                    "expected one fingertip below actor {actor}'s wrist"
                );
                joint(candidates[0])?
            }
        };
        let fingertip = marker.map_or(semantics.fingertip_offset, |m| m.offset);
        ensure!(fingertip.is_finite(), "invalid fingertip offset");

        let mut corrected = [
            vec![hip],
            legs[0][..3].to_vec(),
            legs[1][..3].to_vec(),
            arm.to_vec(),
        ]
        .concat();
        let mut source_slots = Vec::with_capacity(bones.len());
        for &id in bones {
            let index = joint(id)?;
            let slot = corrected
                .iter()
                .position(|&i| i == index)
                .unwrap_or_else(|| {
                    corrected.push(index);
                    corrected.len() - 1
                });
            source_slots.push(slot);
        }
        ensure!(
            corrected.len() == bones.len(),
            "duplicate motion bone binding"
        );
        let mut source_for_joint = vec![None; ids.len()];
        for (slot, &index) in corrected.iter().enumerate() {
            source_for_joint[index] = Some(slot);
        }

        let mut descendants = vec![Vec::new(); ids.len()];
        for i in 0..ids.len() {
            let mut parent = Some(i);
            while let Some(p) = parent {
                descendants[p].push(i);
                parent = parents[p];
            }
        }
        for chain in [&legs[0][..], &legs[1][..], &arm[..]] {
            ensure!(
                chain
                    .windows(2)
                    .all(|pair| descendants[pair[0]].contains(&pair[1])),
                "semantic limb joints must follow the skeleton hierarchy"
            );
        }
        if let Some(sec) = secondary_arm {
            ensure!(
                sec.windows(2)
                    .all(|pair| descendants[pair[0]].contains(&pair[1])),
                "secondary arm joints must follow the skeleton hierarchy"
            );
        }

        Ok(Self {
            published_joints: PoseLayout::new(corrected.iter().map(|&i| ids[i]))?,
            ids,
            parents,
            descendants,
            hip,
            legs,
            arm,
            secondary_arm,
            finger,
            corrected,
            source_slots,
            source_for_joint,
            fingertip,
            palm_offset: semantics.palm.offset,
            palm_frame: semantics.palm.frame()?,
            has_non_uniform_scale,
        })
    }

    /// Build a minimal general hierarchy rig (without humanoid IK limb bindings) for generic UAF actors.
    pub fn simple_hierarchy(ids: Vec<Id>, parents: Vec<Option<usize>>) -> Result<Self> {
        ensure!(
            !ids.is_empty() && ids.len() == parents.len(),
            "simple hierarchy requires non-empty matching ids and parents"
        );
        let n = ids.len();
        let mut descendants = vec![Vec::new(); n];
        for i in 0..n {
            let mut parent = Some(i);
            let mut steps = 0;
            while let Some(p) = parent {
                ensure!(p < n && steps <= n, "invalid or cyclic joint hierarchy");
                descendants[p].push(i);
                parent = parents[p];
                steps += 1;
            }
        }
        let corrected: Vec<usize> = (0..n).collect();
        let source_slots: Vec<usize> = (0..n).collect();
        let source_for_joint: Vec<Option<usize>> = (0..n).map(Some).collect();
        let hip = parents.iter().position(Option::is_none).unwrap_or(0);
        let published_joints = PoseLayout::new(ids.iter().copied())?;
        Ok(Self {
            ids,
            parents,
            descendants,
            hip,
            legs: [[0; 4]; 2],
            arm: [0; 3],
            secondary_arm: None,
            finger: 0,
            corrected,
            published_joints,
            source_slots,
            source_for_joint,
            fingertip: Vec3::ZERO,
            palm_offset: Vec3::ZERO,
            palm_frame: Mat3::IDENTITY,
            has_non_uniform_scale: false,
        })
    }

    /// Affected joint indices in topological parent-before-child order for a set of modified channels.
    pub fn affected(&self, channels: impl Iterator<Item = usize>) -> Box<[usize]> {
        let mut dirty = vec![false; self.ids.len()];
        for channel in channels {
            if let Some(&slot) = self.source_slots.get(channel)
                && let Some(&bone) = self.corrected.get(slot)
            {
                for &i in &self.descendants[bone] {
                    dirty[i] = true;
                }
            }
        }
        dirty
            .iter()
            .enumerate()
            .filter_map(|(i, marked)| marked.then_some(i))
            .collect()
    }
}

/// Reusable worker-thread scratch buffers for UAF TRS pose evaluation.
#[derive(Default)]
pub struct PoseScratch {
    pub local: Vec<TransformTRS>,
    pub world_trs: Vec<TransformTRS>,
    pub world: Vec<Mat4>,
}

/// Mutable view over a skeleton's local TRS transforms and cached character-space poses.
pub struct RigPose<'a> {
    pub rig: &'a HumanoidRig,
    pub local: &'a mut [TransformTRS],
    pub world_trs: &'a mut [TransformTRS],
    pub world: &'a mut [Mat4],
    has_world: bool,
}

impl<'a> RigPose<'a> {
    /// Populate only local TRS transforms without computing world-space FK matrices.
    /// Used on Coarse/Medium LOD actors whose evaluation plan has no procedural/IK tasks.
    pub fn from_trs_local_only(
        rig: &'a HumanoidRig,
        scratch: &'a mut PoseScratch,
        mut read_joint: impl FnMut(usize, Id, Option<usize>) -> Result<TransformTRS>,
    ) -> Result<Self> {
        let n = rig.ids.len();
        scratch.local.clear();
        scratch.world_trs.clear();
        scratch.world.clear();
        scratch.local.reserve(n);
        for (i, &id) in rig.ids.iter().enumerate() {
            scratch
                .local
                .push(read_joint(i, id, rig.source_for_joint[i])?);
        }
        Ok(Self {
            rig,
            local: &mut scratch.local,
            world_trs: &mut scratch.world_trs,
            world: &mut scratch.world,
            has_world: false,
        })
    }

    pub fn from_trs(
        rig: &'a HumanoidRig,
        scratch: &'a mut PoseScratch,
        mut read_joint: impl FnMut(usize, Id, Option<usize>) -> Result<TransformTRS>,
    ) -> Result<Self> {
        let n = rig.ids.len();
        scratch.local.clear();
        scratch.world_trs.clear();
        scratch.world.clear();
        scratch.local.reserve(n);
        scratch.world_trs.reserve(n);
        scratch.world.reserve(n);
        for (i, &id) in rig.ids.iter().enumerate() {
            let local_trs = read_joint(i, id, rig.source_for_joint[i])?;
            scratch.local.push(local_trs);
            let (w_trs, w_mat) = match rig.parents[i] {
                None => (local_trs, local_trs.to_mat4()),
                Some(p) if !rig.has_non_uniform_scale && local_trs.has_uniform_scale() => {
                    let combined = scratch.world_trs[p].mul_trs(local_trs);
                    (combined, combined.to_mat4())
                }
                Some(p) => {
                    let m = scratch.world[p] * local_trs.to_mat4();
                    (TransformTRS::from_mat4(m), m)
                }
            };
            scratch.world_trs.push(w_trs);
            scratch.world.push(w_mat);
        }
        Ok(Self {
            rig,
            local: &mut scratch.local,
            world_trs: &mut scratch.world_trs,
            world: &mut scratch.world,
            has_world: true,
        })
    }

    #[inline]
    fn step_joint(&mut self, i: usize) {
        let local_trs = self.local[i];
        match self.rig.parents[i] {
            None => {
                self.world_trs[i] = local_trs;
                self.world[i] = local_trs.to_mat4();
            }
            Some(p) if !self.rig.has_non_uniform_scale && local_trs.has_uniform_scale() => {
                let combined = self.world_trs[p].mul_trs(local_trs);
                self.world_trs[i] = combined;
                self.world[i] = combined.to_mat4();
            }
            Some(p) => {
                let m = self.world[p] * local_trs.to_mat4();
                self.world_trs[i] = TransformTRS::from_mat4(m);
                self.world[i] = m;
            }
        }
    }

    pub fn forward(&mut self) {
        if !self.has_world {
            return;
        }
        for i in 0..self.rig.ids.len() {
            self.step_joint(i);
        }
    }

    pub fn refresh(&mut self, joints: &[usize]) {
        if !self.has_world {
            return;
        }
        for &i in joints {
            self.step_joint(i);
        }
    }

    pub fn refresh_subtree(&mut self, joint: usize) {
        if !self.has_world {
            return;
        }
        for &i in &self.rig.descendants[joint] {
            self.step_joint(i);
        }
    }

    #[inline]
    pub fn position(&self, i: usize) -> Vec3 {
        self.world_trs[i].translation
    }

    #[inline]
    pub fn rotation(&self, i: usize) -> Quat {
        self.world_trs[i].rotation
    }

    pub fn translate_world(&mut self, i: usize, delta: Vec3) {
        let offset = match self.rig.parents[i] {
            None => delta,
            Some(p) if !self.rig.has_non_uniform_scale => {
                (self.world_trs[p].rotation.conjugate() * delta)
                    / self.world_trs[p].scale.max(Vec3::splat(1e-6))
            }
            Some(p) => self.world[p].inverse().transform_vector3(delta),
        };
        self.local[i].translation += offset;
        self.refresh_subtree(i);
    }

    pub fn rotate_world(&mut self, i: usize, world_rotation: Quat) {
        let parent_rot = self.rig.parents[i].map_or(Quat::IDENTITY, |p| self.world_trs[p].rotation);
        self.local[i].rotation = (parent_rot.conjugate() * world_rotation).normalize();
        self.refresh_subtree(i);
    }

    /// Swing segment `i -> child` toward `goal` while preserving the authored axial twist around the bone axis.
    pub fn aim(&mut self, i: usize, child: usize, goal: Vec3) {
        let current_rot = self.rotation(i);
        let from = (self.position(child) - self.position(i)).normalize_or_zero();
        let to = (goal - self.position(i)).normalize_or_zero();
        if from != Vec3::ZERO && to != Vec3::ZERO {
            // Shortest-arc swing from `from` to `to` has zero twist component around `from x to`,
            // preserving the bone's authored roll around its longitudinal axis!
            let swing = Quat::from_rotation_arc(from, to);
            self.rotate_world(i, (swing * current_rot).normalize());
        }
    }

    /// Swing segment `i -> child` toward `goal` and explicitly preserve longitudinal twist from `authored_world_rot`.
    pub fn aim_preserving_twist(
        &mut self,
        i: usize,
        child: usize,
        goal: Vec3,
        authored_world_rot: Quat,
        bone_local_axis: Vec3,
    ) {
        let to = (goal - self.position(i)).normalize_or_zero();
        if to == Vec3::ZERO {
            return;
        }
        if let Some(axis_local) = bone_local_axis.try_normalize() {
            let authored_dir = (authored_world_rot * axis_local).normalize_or_zero();
            if authored_dir != Vec3::ZERO {
                let swing = Quat::from_rotation_arc(authored_dir, to);
                self.rotate_world(i, (swing * authored_world_rot).normalize());
                return;
            }
        }
        self.aim(i, child, goal);
    }

    /// Analytic Two-Bone IK in TRS space: preserves segment lengths, bends toward world `pole`, and sets `c` rotation.
    pub fn solve(&mut self, [a, b, c]: [usize; 3], target: Vec3, pole: Vec3, rotation: Quat) {
        let root = self.position(a);
        let joint = self.position(b);
        let end = self.position(c);
        let (l1, l2) = (root.distance(joint), joint.distance(end));
        if l1.min(l2) < 1e-5 {
            return;
        }
        let axis = (target - root)
            .try_normalize()
            .or_else(|| (end - root).try_normalize())
            .unwrap_or(Vec3::Z);
        let d = root
            .distance(target)
            .clamp((l1 - l2).abs() + 1e-6, l1 + l2 - 1e-6);
        let along = (l1 * l1 - l2 * l2 + d * d) / (2. * d);
        let bend = (pole - axis * pole.dot(axis))
            .try_normalize()
            .unwrap_or_else(|| axis.any_orthonormal_vector());
        let elbow = root + along * axis + (l1 * l1 - along * along).max(0.).sqrt() * bend;
        self.aim(a, b, elbow);
        self.aim(b, c, root + d * axis);
        self.rotate_world(c, rotation);
    }

    /// Materialize final published joint `Mat4` matrices exactly once at the end of evaluation.
    pub fn publish_matrices(&self) -> Vec<Mat4> {
        #[cfg(test)]
        let _timer = crate::cpu_probe::time("Display publish matrices");
        self.rig
            .corrected
            .iter()
            .map(|&i| self.local[i].to_mat4())
            .collect()
    }
}
