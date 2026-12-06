//! Experiment-owned cooked demo assets (Stanford Dragon, Basalt Ridge, photogrammetry scans).
use crate::{
    assets::{
        cache_dir,
        library::DRAGON,
        primitives::{BASALT_ARCHIVE_URI, DRAGON_ARCHIVE_URI, rocky_tile},
        spawn_image_texture,
    },
    render::clusters::archive::{self, CookedAsset},
    scene::{Entity, GiHitMaterial, Id, Material, Mesh, PbrMap, Shading, World},
};
use anyhow::Result;
use glam::Vec3;
use std::path::Path;

/// Merge the four high-detail Stanford Dragon submeshes from `dragon_core.gltf` into a single `Mesh`.
pub fn dragon_mesh() -> Result<Mesh> {
    let mut imported = World::default();
    crate::import::import(&mut imported, DRAGON.path())?;
    let mut mesh = Mesh {
        positions: vec![],
        normals: vec![],
        uv: vec![],
        indices: vec![],
        joints: vec![],
        weights: vec![],
    };
    for e in imported
        .entities
        .values()
        .filter(|e| e.name.ends_with("_Dragon"))
    {
        if let Some(part) = &e.mesh {
            let base = mesh.positions.len() as u32;
            mesh.positions.extend_from_slice(&part.positions);
            mesh.normals.extend_from_slice(&part.normals);
            mesh.uv.extend_from_slice(&part.uv);
            mesh.indices.extend(part.indices.iter().map(|i| i + base));
        }
    }
    anyhow::ensure!(
        !mesh.indices.is_empty(),
        "dragon primitives missing from glTF"
    );
    Ok(mesh)
}

pub(crate) fn load_or_cook_basalt_ridge() -> Result<CookedAsset> {
    let dir = cache_dir().join("shared");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("basalt-v2.clod");
    if !path.try_exists()? {
        archive::cook_and_save(&path, rocky_tile(64), None, false)?;
    }
    archive::load(&path)
}

pub(crate) fn load_or_cook_dragon() -> Result<CookedAsset> {
    let dir = cache_dir().join("shared");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("stanford-dragon-v1.clod");
    if !path.try_exists()? {
        archive::cook_and_save(&path, dragon_mesh()?, None, false)?;
    }
    archive::load(&path)
}

pub(crate) fn spawn_dragon_clod(w: &mut World, name: &str) -> Result<(Id, f32, Vec3)> {
    let asset = load_or_cook_dragon()?;
    let (d_min, d_max) = asset.mesh.positions.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(Vec3::from(p)), hi.max(Vec3::from(p))),
    );
    let scale = 4.2 / (d_max.y - d_min.y).max(0.01);
    let pivot = Vec3::new(
        (d_min.x + d_max.x) * 0.5,
        d_min.y,
        (d_min.z + d_max.z) * 0.5,
    );
    let id = asset.spawn_archived(w, name, DRAGON_ARCHIVE_URI);
    Ok((id, scale, pivot))
}

/// Spawn a checked-in photogrammetry `.clod` geometry and its physical PBR textures.
pub(crate) fn spawn_scan(w: &mut World, id: &str) -> Result<(Id, Id)> {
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

pub(crate) fn resolve_shared_archive(uri: &str) -> Option<Result<CookedAsset>> {
    if uri == DRAGON_ARCHIVE_URI {
        Some(load_or_cook_dragon())
    } else if uri == BASALT_ARCHIVE_URI {
        Some(load_or_cook_basalt_ridge())
    } else {
        None
    }
}
