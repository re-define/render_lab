use crate::{
    assets::{self, foliage, primitives::spawn_material},
    experiments::citadel::assets as citadel,
    import,
    render::clusters::{RegionClusterBinding, archive},
    scene::{Entity, Id, Material, Mesh, PbrMap, PlantBone, World},
};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

pub(super) const PINE_WOOD: usize = 0;
pub(super) const BROAD_WOOD: usize = 2;
pub(super) const SCAN_BRANCH: usize = 4;
pub(super) const SCAN_TRUNK: usize = 6;
pub(super) const FERN: usize = 7;
pub(super) const ROCK: usize = 8;
pub(super) const STUMP: usize = 9;
pub(super) const GRASS: usize = 10;
pub(super) struct Palette {
    pub bindings: Vec<RegionClusterBinding>,
    pub soil: Id,
    pub water: Id,
    pub horizon: Option<Id>,
}

fn scanned_tree(world: &mut World, glb: &Path) -> Result<[(Id, Id); 3]> {
    ensure!(
        glb.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("glb")),
        "scan_tree_model requires a self-contained GLB"
    );
    let cache = assets::cache_dir()
        .join("mistwood-scan")
        .join(assets::key_name(&assets::content_key(
            "mistwood-tree",
            1,
            &fs::read(glb)?,
        )));
    fs::create_dir_all(&cache)?;
    let roots = import::import(world, glb)?;
    let instances: Vec<_> = world
        .entities
        .iter()
        .filter(|(_, e)| e.parent.is_some_and(|p| roots.contains(&p)))
        .filter_map(|(&id, e)| e.instance.as_ref().map(|v| (id, v.mesh, v.material)))
        .collect();
    let mut parts = [None; 3];
    for (node, id, material) in instances {
        let mat = material.context("missing scanned tree material")?;
        let name = world.entities[&mat].name.clone();
        let k = match name.rsplit('_').next() {
            Some("branches") => 0,
            Some("leaves") => 1,
            Some("trunk") => 2,
            _ => anyhow::bail!("unexpected tree surface {name}"),
        };
        let path = cache.join(format!("{k}.clod"));
        if !path.exists() {
            let mut mesh = world.entities[&id]
                .mesh
                .as_deref()
                .context("missing scan mesh")?
                .clone();
            let rig = if k == 1 {
                let bones = [
                    PlantBone {
                        parent: None,
                        pivot: [0.; 3],
                        bend: 0.,
                    },
                    PlantBone {
                        parent: Some(0),
                        pivot: [0., 1.8, 0.],
                        bend: 0.012,
                    },
                ];
                mesh.weights = mesh
                    .positions
                    .iter()
                    .map(|p| {
                        let t = ((p[1] - 1.8) / 2.7).clamp(0., 1.);
                        [1. - t, t, 0., 0.]
                    })
                    .collect();
                mesh.joints = vec![[0, 1, 0, 0]; mesh.positions.len()];
                Some(foliage::rig(&mesh, &bones, Some(0.075)))
            } else {
                None
            };
            archive::cook_and_save(&path, mesh, rig, false)?;
        }
        *world.entities.get_mut(&id).unwrap() =
            archive::load(&path)?.into_archived_entity(&name, &path);
        world.entities.remove(&node);
        ensure!(parts[k].replace((id, mat)).is_none(), "duplicate tree part");
    }
    for root in roots {
        world.entities.remove(&root);
    }
    Ok([
        parts[0].context("missing branches")?,
        parts[1].context("missing leaves")?,
        parts[2].context("missing trunk")?,
    ])
}

fn spruce(w: &mut World, bark: Id, needles: Id) -> Result<Vec<(Id, Id)>> {
    let dir = assets::cache_dir().join("mistwood-spruce-v1");
    fs::create_dir_all(&dir)?;
    let wood = dir.join("wood.clod");
    let canopy = dir.join("canopy.clod");
    if !wood.exists() || !canopy.exists() {
        let (branches, leaves, bones) = foliage::tree(0x71b9, foliage::Species::Spruce);
        for (mesh, cell, path) in [(branches, None, &wood), (leaves, Some(0.18), &canopy)] {
            let rig = foliage::rig(&mesh, &bones, cell);
            archive::cook_and_save(path, mesh, Some(rig), false)?;
        }
    }
    Ok(vec![
        (
            archive::load(&wood)?.spawn_archived(w, "Spruce trunk", &wood),
            bark,
        ),
        (
            archive::load(&canopy)?.spawn_archived(w, "Spruce boughs", &canopy),
            needles,
        ),
    ])
}

pub(super) fn load(
    w: &mut World,
    distant_crowns: bool,
    transmission: f32,
    scan: Option<&Path>,
) -> Result<Palette> {
    let bark = spawn_material(w, "Weathered bark", [0.20, 0.115, 0.065], 0., 0.89);
    let needle = spawn_material(w, "Pine needles", [0.11, 0.25, 0.125], 0., 0.84);
    let leaf = spawn_material(w, "Valley broadleaf", [0.20, 0.34, 0.12], 0., 0.86);
    let frond = spawn_material(w, "Fern fronds", [0.18, 0.33, 0.095], 0., 0.82);
    let tree = |w: &mut World, path: &str, mat| -> Result<(Id, Id)> {
        Ok((
            citadel::load_or_cook(path)?.spawn_archived(w, path, path),
            mat,
        ))
    };
    let mut parts = spruce(w, bark, needle)?;
    parts.push(tree(w, citadel::SACRED_BANYAN_WOOD_CLOD, bark)?);
    parts.push(tree(w, citadel::SACRED_BANYAN_CANOPY_CLOD, leaf)?);
    let scan = scan.unwrap_or_else(|| Path::new("assets/environments/mistwood/tree-small-02.glb"));
    parts.extend(
        scanned_tree(w, scan).with_context(|| format!("Mistwood scan {}", scan.display()))?,
    );
    parts.push(tree(w, citadel::BLOSSOM_FERN_CLOD, frond)?);
    parts.push(crate::experiments::shared_assets::spawn_scan(
        w,
        "boulder_01",
    )?);
    parts.push(crate::experiments::shared_assets::spawn_scan(
        w,
        "tree_stump_01",
    )?);
    let mut grass = Mesh::default();
    let mut rng = foliage::Random::new(1349);
    for n in 0..16 {
        let (tuft, _) = foliage::river_grass(n + 73, (n % 3) as usize);
        let angle = rng.next() * std::f32::consts::TAU;
        let radius = 2.5 * rng.next().sqrt();
        let offset = glam::Vec3::new(angle.cos() * radius, 0., angle.sin() * radius);
        let first = grass.positions.len() as u32;
        grass.positions.extend(
            tuft.positions
                .into_iter()
                .map(|p| (glam::Vec3::from(p) + offset).into())
                .collect::<Vec<[f32; 3]>>(),
        );
        grass.normals.extend(tuft.normals);
        grass.uv.extend(tuft.uv);
        grass
            .indices
            .extend(tuft.indices.into_iter().map(|i| i + first));
    }
    let grass_id = w.spawn(Entity {
        name: "Woodland sedge patch".into(),
        mesh: Some(std::sync::Arc::new(grass)),
        ..Default::default()
    });
    crate::render::clusters::prepare_selected(w, |id, _| id == grass_id)?;
    parts.push((
        grass_id,
        spawn_material(w, "Woodland sedges", [0.19, 0.32, 0.075], 0., 0.84),
    ));
    for slot in [PINE_WOOD + 1, BROAD_WOOD + 1, SCAN_BRANCH + 1, FERN, GRASS] {
        let leaf = w
            .entities
            .get_mut(&parts[slot].1)
            .and_then(|e| e.material.as_mut())
            .context("missing Mistwood leaf material")?;
        leaf.surface.diffuse_transmission = transmission;
    }
    let folder = "assets/environments/mistwood";
    let color =
        assets::spawn_image_texture(w, "Forest litter", &format!("{folder}/floor-base.jpg"))?;
    let arm =
        assets::spawn_image_texture(w, "Forest floor ARM", &format!("{folder}/floor-arm.jpg"))?;
    let soil = w.spawn(Entity {
        name: "Forest floor PBR".into(),
        material: Some(Box::new(Material {
            texture: Some(color),
            pbr_map: Some(PbrMap::MetallicRoughness(arm)),
            base_color: [0.72, 0.76, 0.60, 1.],
            roughness: 1.,
            metallic: 0.,
            ..Default::default()
        })),
        ..Default::default()
    });
    let water = spawn_material(w, "Creek water", [0.045, 0.16, 0.15], 0.22, 0.14);
    let horizon = distant_crowns.then(|| horizon_material(w));
    let bindings = parts
        .into_iter()
        .enumerate()
        .map(|(i, (mesh, mat))| RegionClusterBinding::new(i as u64 + 1, mesh, mat))
        .collect();
    Ok(Palette {
        bindings,
        soil,
        water,
        horizon,
    })
}

fn horizon_material(w: &mut World) -> Id {
    let mut shades = Vec::new();
    for (species, rgb) in [
        [0.035, 0.095, 0.045],
        [0.055, 0.12, 0.043],
        [0.05, 0.105, 0.038],
    ]
    .into_iter()
    .enumerate()
    {
        for (tone, factor) in [0.64, 0.90, 1.15].into_iter().enumerate() {
            shades.push((species * 3 + tone, rgb.map(|c| c * factor), 0.9, 0.));
        }
    }
    shades.push((9, [0.09, 0.055, 0.028], 0.95, 0.));
    let foliage_palette = assets::primitives::spawn_surface_palette(
        w,
        "Forest horizon palette",
        shades.len(),
        &shades,
    );
    w.spawn(Entity {
        name: "Distant foliage and wood".into(),
        material: Some(Box::new(Material {
            base_color: [1.; 4],
            roughness: 1.,
            metallic: 0.,
            pbr_map: Some(PbrMap::SurfacePalette(foliage_palette)),
            ..Default::default()
        })),
        ..Default::default()
    })
}
