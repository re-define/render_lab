//! Tier 2 per-instance dynamic skeletons in compact 48-byte object-space `BonePose` (`float3x4`)
//! format matching UE5 Nanite Skeletons (`shaders/common/weighted_geometry.slang`).
use super::*;
use crate::render::{RenderInstance, geometry::SkinnedLods};

/// Identity 48-byte row-major 3x4 affine `BonePose` (`[r0, r1, r2]`).
pub(super) const IDENTITY_BONE_POSE: [f32; 12] = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];

pub(super) fn encode_bone_pose(m: Mat4) -> [f32; 12] {
    let t = m.transpose().to_cols_array();
    t[..12].try_into().unwrap()
}

pub(super) struct Palettes {
    pub current: Resource,
    pub previous: Option<Resource>,
    pub stride: u32,
}

pub(super) fn upload(
    g: &mut FrameGraph,
    s: &Snapshot,
    asset: &MeshAsset,
    slots: &[usize],
) -> Result<Palettes> {
    let bounds = asset
        .skinned_lods
        .get_or_init(|| SkinnedLods::new(&asset.mesh))
        .as_ref()
        .context("invalid cluster skin influences")?;
    let joints = bounds.joint_count();
    // Slot 0 stores the 48-byte actor header:
    //   r0 = conservative world actorSphere (xyz, radius)
    //   r1 = (maxScale, maxObjectDisplacement, priorValid, 0)
    //   r2 = reserved
    // Followed by `joints` compact 48-byte object-space BonePoses.
    let stride = joints + 1;
    let mut current = Vec::<[f32; 12]>::with_capacity(
        slots
            .len()
            .checked_mul(stride)
            .context("cluster pose capacity overflow")?,
    );
    let mut previous = s
        .temporal
        .as_ref()
        .map(|_| Vec::<[f32; 12]>::with_capacity(current.capacity()));
    let mut world_bones = Vec::with_capacity(joints);
    let mut local_bones = Vec::with_capacity(joints);
    let mut append =
        |out: &mut Vec<[f32; 12]>, row: &RenderInstance, cull: bool, valid: bool| -> Result<()> {
            world_bones.clear();
            local_bones.clear();
            let inv_model = if row.model.determinant().abs() > 1e-12 {
                row.model.inverse()
            } else {
                Mat4::IDENTITY
            };
            if let Some(palette) = &row.palette {
                ensure!(palette.len() >= joints, "cluster joint index out of range");
                for &m in &palette[..joints] {
                    let world = row.palette_root * m;
                    world_bones.push(world);
                    local_bones.push(inv_model * world);
                }
            } else {
                world_bones.resize(joints, row.model);
                local_bones.resize(joints, Mat4::IDENTITY);
            }
            let header = if cull {
                let sphere = bounds
                    .sphere(row.model, &world_bones)
                    .context("invalid posed cluster bounds")?;
                let model_scale = [row.model.x_axis, row.model.y_axis, row.model.z_axis]
                    .into_iter()
                    .map(|c| c.truncate().length())
                    .fold(0f32, f32::max);
                let bone_scale = world_bones
                    .iter()
                    .map(|m| {
                        m.x_axis
                            .length()
                            .max(m.y_axis.length())
                            .max(m.z_axis.length())
                    })
                    .fold(model_scale, f32::max);
                let max_disp = bounds.max_local_displacement(&local_bones);
                [
                    sphere[0], sphere[1], sphere[2], sphere[3], bone_scale, max_disp, 1., 0., 0.,
                    0., 0., 0.,
                ]
            } else {
                [
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                    if valid { 1. } else { 0. },
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                ]
            };
            out.push(header);
            for &local in &local_bones {
                out.push(encode_bone_pose(local));
            }
            Ok(())
        };
    for &i in slots {
        let row = &s.scene.instances[i];
        append(&mut current, row, true, true)?;
        if let Some(old) = &mut previous {
            let prior = s
                .temporal
                .as_ref()
                .and_then(|f| f.previous_instance(&s.scene, row));
            append(
                old,
                prior.map_or(row.as_ref(), |(_, r)| r),
                false,
                prior.is_some(),
            )?;
        }
    }
    Ok(Palettes {
        current: g.input(
            "Cluster skeletal poses",
            bytemuck::cast_slice(&current).to_vec(),
        ),
        previous: previous.map(|old| {
            g.input(
                "Prior cluster skeletal poses",
                bytemuck::cast_slice(&old).to_vec(),
            )
        }),
        stride: stride.try_into()?,
    })
}
