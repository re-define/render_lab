//! Each actor owns a world-space pose. Pages contain only immutable bind vertices and influences.
use super::*;
use crate::render::{RenderInstance, geometry::SkinnedLods};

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
    // The first matrix stores a conservative world sphere, then the unweighted transform and bones.
    let stride = joints + 2;
    let mut current = Vec::with_capacity(
        slots
            .len()
            .checked_mul(stride)
            .context("cluster pose capacity overflow")?,
    );
    let mut previous = s
        .temporal
        .as_ref()
        .map(|_| Vec::with_capacity(current.capacity()));
    let append = |out: &mut Vec<Mat4>, row: &RenderInstance, cull: bool| -> Result<()> {
        let start = out.len();
        out.extend([Mat4::ZERO, row.model]);
        if let Some(palette) = &row.palette {
            ensure!(palette.len() >= joints, "cluster joint index out of range");
            out.extend(palette[..joints].iter().map(|m| row.palette_root * *m));
        } else {
            out.extend(std::iter::repeat_n(row.model, joints));
        }
        if cull {
            let sphere = bounds
                .sphere(row.model, &out[start + 2..])
                .context("invalid posed cluster bounds")?;
            let scale = out[start + 1..]
                .iter()
                .map(|m| {
                    m.x_axis
                        .length()
                        .max(m.y_axis.length())
                        .max(m.z_axis.length())
                })
                .fold(0f32, f32::max);
            out[start].x_axis = sphere.into();
            out[start].y_axis.x = scale;
        }
        Ok(())
    };
    for &i in slots {
        let row = &s.scene.instances[i];
        append(&mut current, row, true)?;
        if let Some(old) = &mut previous {
            let prior = s
                .temporal
                .as_ref()
                .and_then(|f| f.previous_instance(&s.scene, row));
            let header = old.len();
            append(old, prior.map_or(row.as_ref(), |(_, r)| r), false)?;
            old[header].w_axis.w = f32::from(prior.is_some());
        }
    }
    let bytes = |matrices: Vec<Mat4>| {
        let mut bytes = Vec::with_capacity(matrices.len() * 64);
        for m in matrices {
            bytes.extend_from_slice(bytemuck::bytes_of(&m.to_cols_array()));
        }
        bytes
    };
    Ok(Palettes {
        current: g.input("Cluster skeletal poses", bytes(current)),
        previous: previous.map(|old| g.input("Prior cluster skeletal poses", bytes(old))),
        stride: stride.try_into()?,
    })
}
