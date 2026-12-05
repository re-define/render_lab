//! Shared checked-in photogrammetry geometry and physical materials.
use super::spawn_image_texture;
use crate::{
    render::clusters::archive,
    scene::{Entity, GiHitMaterial, Id, Material, PbrMap, Shading, World},
};
use anyhow::Result;
use std::path::Path;
pub(crate) fn spawn(w: &mut World, id: &str) -> Result<(Id, Id)> {
    let base = format!("assets/environments/{id}");
    let path = format!("{base}/{id}.clod");
    let mesh = archive::load(Path::new(&path))?.spawn_archived(w, id, &path);
    let tex = |w: &mut World, channel: &str| {
        spawn_image_texture(w, id, &format!("{base}/textures/{id}_{channel}_1k.jpg"))
    };
    let color = tex(w, "diff")?;
    let arm = tex(w, "arm")?;
    let material = w.spawn(Entity {
        name: format!("{id} scanned surface"),
        material: Some(Box::new(Material {
            shading: Shading::Pbr,
            base_color: [1.; 4],
            texture: Some(color),
            pbr_map: Some(PbrMap::MetallicRoughness(arm)),
            metallic: 0.,
            roughness: 1.,
            gi_hit: GiHitMaterial {
                two_sided: true,
                ..Default::default()
            },
            ..Default::default()
        })),
        ..Default::default()
    });
    Ok((mesh, material))
}
