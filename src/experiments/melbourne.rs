//! Offline conversion and runtime assembly of the City of Melbourne CBD survey.
use crate::{
    render::{Camera, CameraRoute, clusters},
    scene::{
        ComponentSet, Entity, Light, Material, MaterialInstance, MaterialParameters, World,
        regions::{CELL, VisualAsset, VisualPart, VisualSector, WorldIndex},
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Settings {
    visual_horizon_metres: f32,
    sun_direction: [f32; 3],
    sun_color: [f32; 3],
    sun_intensity: f32,
    components: ComponentSet,
}

#[derive(Deserialize)]
struct Survey {
    tiles: Vec<Tile>,
    depth: u32,
    attribution: String,
}

#[derive(Deserialize)]
struct Tile {
    id: u32,
    origin: [f32; 3],
    bounds: [f32; 4],
    triangles: usize,
    geometry_sha256: String,
    texture_sha256: String,
}

pub fn world(root: &Path, cook: bool) -> Result<(World, Value)> {
    let body = fs::read(root.join("survey.json")).context("run tools/fetch_melbourne.py first")?;
    let survey: Survey = serde_json::from_slice(&body)?;
    ensure!(!survey.tiles.is_empty(), "empty city survey");
    let config = fs::read("config/melbourne-cbd.json")?;
    let settings: Settings = serde_json::from_slice(&config)?;
    let key = Sha256::new()
        .chain_update(&body)
        .chain_update(&config)
        .finalize();
    let dir = root.join(format!("native-v1-{key:x}"));
    if cook {
        fs::create_dir_all(&dir)?;
    } else {
        ensure!(
            dir.join("directory-v3.json").is_file(),
            "cook the native city directory first"
        );
    }
    let mut world = World::default();
    let mut materials = Vec::new();
    let mut texture_ids = Vec::new();
    let pages = dir.join("material-pages-v2");
    if cook {
        fs::create_dir_all(&pages)?;
    }
    for tile in &survey.tiles {
        let path = pages.join(format!("{}.pages", tile.id));
        if cook && !path.with_extension("tail").is_file() {
            let jpg = fs::read(root.join(tile.id.to_string()).join("albedo.jpg"))?;
            ensure!(
                format!("{:x}", Sha256::digest(&jpg)) == tile.texture_sha256,
                "changed photograph {}",
                tile.id
            );
            crate::scene::TexturePages::cook(&path, image::load_from_memory(&jpg)?.into_rgba8())?;
        }
        let (tail, spec) = crate::scene::TexturePages::open(&path)?;
        texture_ids.push(world.spawn(Entity {
            texture: Some(Arc::new(tail)),
            texture_pages: spec.map(Arc::new),
            ..Default::default()
        }));
        materials.push(world.spawn(Entity::default()));
    }
    // Keep the IDs already referenced by cooked geometry sectors.
    let definition = world.spawn(Entity {
        name: "Photogrammetry surface".into(),
        material: Some(Material {
            base_color: [1.; 4],
            roughness: 1.,
            ..Default::default()
        }),
        ..Default::default()
    });
    for (&id, texture) in materials.iter().zip(texture_ids) {
        world.entities.get_mut(&id).unwrap().material_instance = Some(MaterialInstance {
            definition,
            parameters: MaterialParameters {
                texture: Some(texture),
                ..Default::default()
            },
        });
    }
    let index = WorldIndex::open_or_cook(&dir, |directory| {
        let scratch = tempfile::tempdir_in(directory)?;
        let mut sectors = Vec::new();
        let mut pages = 0u64;
        let mut meshlets = 0usize;
        for (tile, &material) in survey.tiles.iter().zip(&materials) {
            let input = root.join(tile.id.to_string());
            ensure!(
                format!("{:x}", Sha256::digest(fs::read(input.join("mesh.bin"))?))
                    == tile.geometry_sha256,
                "changed source geometry {}",
                tile.id
            );
            let mut imported = World::default();
            crate::import::import(&mut imported, &input.join("mesh.gltf"))?;
            let e = imported
                .entities
                .values()
                .find_map(|e| e.mesh.as_ref())
                .context("missing tile mesh")?;
            ensure!(
                e.indices.len() / 3 == tile.triangles,
                "lost source faces in tile {}",
                tile.id
            );
            let path = scratch.path().join(format!("{}.clod", tile.id));
            let stats = clusters::archive::cook_and_save(&path, (**e).clone(), None, false)?;
            pages += u64::from(stats.streamed_pages);
            meshlets += stats.meshlets;
            let asset = VisualAsset::cook_cluster(directory, &path)?;
            let p = Vec3::from(tile.origin);
            let cell = [(p.x / CELL).floor() as i64, (p.z / CELL).floor() as i64];
            let offset = p - Vec3::new(cell[0] as f32 * CELL, 0., cell[1] as f32 * CELL);
            let [x, z, xx, zz] = tile.bounds;
            sectors.push(VisualSector {
                cell,
                bounds: [x + offset.x, z + offset.z, xx + offset.x, zz + offset.z],
                parts: vec![VisualPart {
                    name: format!("CBD survey tile {}", tile.id),
                    asset,
                    material,
                    local: Mat4::from_translation(offset),
                    components: Default::default(),
                }],
            });
        }
        let mut index = WorldIndex::cook(directory, vec![], [])?;
        index.set_visual_sectors(settings.visual_horizon_metres, sectors)?;
        let inventory = json!({"source_depth":survey.depth, "source_triangles":survey.tiles.iter().map(|t|t.triangles).sum::<usize>(),
            "sectors":survey.tiles.len(), "photographic_materials":materials.len(), "meshlets":meshlets,
            "geometry_pages":pages, "visual_horizon_metres":settings.visual_horizon_metres, "attribution":survey.attribution});
        fs::write(
            directory.join("inventory.json"),
            serde_json::to_vec_pretty(&inventory)?,
        )?;
        Ok(index)
    })?;
    world.regions = Some(Arc::new(index));
    let mut components = settings.components;
    components.insert(MODULE.key.to_owned(), Value::Bool(true));
    world.spawn(Entity {
        name: "CBD daylight".into(),
        light: Some(Light::directional(
            settings.sun_color,
            settings.sun_intensity,
        )),
        local: Light::aiming(settings.sun_direction.into())?,
        components,
        ..Default::default()
    });
    let inventory = serde_json::from_slice(&fs::read(dir.join("inventory.json"))?)?;
    Ok((world, inventory))
}

pub(super) const MODULE: super::assembly::Registration = super::assembly::Registration {
    key: "lab.melbourne.tour",
    root_writers: &[],
    primary: super::assembly::Primary::Visibility,
    restore: None,
    install: |_, assembly| {
        assembly.camera = Some(camera(0.));
        assembly.camera_route = Some(ROUTE);
        Ok(())
    },
};

const ROUTE: CameraRoute = CameraRoute {
    seconds: 60.,
    sample: camera,
};

fn camera(t: f32) -> Camera {
    let x = -1220. + 2440. * t;
    let eye = Vec3::new(
        x,
        265. + 45. * (std::f32::consts::TAU * t).cos(),
        300. - 370. * t,
    );
    let target = eye + Vec3::new(170., -180., -145.);
    let arm = eye - target;
    Camera {
        target,
        distance: arm.length(),
        yaw: arm.x.atan2(arm.z),
        pitch: (arm.y / arm.length()).asin(),
        ..Default::default()
    }
}
