use super::Settings;
use crate::scene::{
    Id,
    regions::{CELL, VisualAsset, VisualPart, VisualSector},
};
use glam::{Mat4, Vec3};
pub(super) fn part(
    name: impl Into<String>,
    asset: VisualAsset,
    material: Id,
    local: Mat4,
) -> VisualPart {
    VisualPart {
        name: name.into(),
        asset,
        material,
        local,
        components: [(
            crate::render::lighting::shadows::RECEIVER_ONLY.into(),
            true.into(),
        )]
        .into(),
    }
}
/// Store sub-cell translations relative to the integer sector anchor.
pub(super) fn sector(
    cfg: &Settings,
    x: f32,
    z: f32,
    mut bounds: [f32; 4],
    mut parts: Vec<VisualPart>,
) -> VisualSector {
    let dx = (x / CELL).floor() as i64;
    let dz = (z / CELL).floor() as i64;
    let offset = Vec3::new(x - dx as f32 * CELL, 0., z - dz as f32 * CELL);
    for p in &mut parts {
        p.local = Mat4::from_translation(offset) * p.local
    }
    for i in [0, 2] {
        bounds[i] += offset.x;
        bounds[i + 1] += offset.z;
    }
    VisualSector {
        cell: [cfg.origin[0] + dx, cfg.origin[1] + dz],
        bounds,
        parts,
    }
}
