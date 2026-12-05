//! High-precision architectural/sculptural and botanical assets cooked into `assets/citadel/*.clod`.
mod botanical;
mod monuments;
mod sculptor;
pub mod streaming_assets;

pub(crate) use monuments::build_stepped_pedestal;

use crate::{
    render::clusters::archive::{self, CookedAsset, CookedSummary},
    scene::{Id, World},
};
use anyhow::Result;
use std::path::Path;

const ASSET_DIR: &str = "assets/citadel";

pub const ASTRAL_SPIRE_CLOD: &str = "assets/citadel/astral_spire.clod";
pub const CORINTHIAN_ARCH_CLOD: &str = "assets/citadel/corinthian_arch.clod";
pub const RUNIC_OBELISK_CLOD: &str = "assets/citadel/runic_obelisk.clod";
pub const SANCTUARY_SHRINE_CLOD: &str = "assets/citadel/sanctuary_shrine.clod";
pub const RELIEF_MEDALLION_CLOD: &str = "assets/citadel/relief_medallion.clod";
pub const SACRED_BANYAN_WOOD_CLOD: &str = "assets/citadel/sacred_banyan_wood.clod";
pub const SACRED_BANYAN_CANOPY_CLOD: &str = "assets/citadel/sacred_banyan_canopy.clod";
pub const IMPERIAL_PINE_WOOD_CLOD: &str = "assets/citadel/imperial_pine_wood.clod";
pub const IMPERIAL_PINE_CANOPY_CLOD: &str = "assets/citadel/imperial_pine_canopy.clod";
pub const BLOSSOM_FERN_CLOD: &str = "assets/citadel/blossom_fern.clod";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CitadelSurface {
    Gold = 0,
    Bronze = 1,
    Marble = 2,
    Basalt = 3,
    Jade = 4,
    Limestone = 5,
    Porphyry = 6,
    Sapphire = 7,
}

/// Spawn the 2-row physical `SurfacePalette` texture (`sRGB albedo` + `roughness/metallic`)
/// shared by all Citadel hard-surface Cluster LOD monuments.
pub fn spawn_surface_palette(world: &mut World) -> Id {
    use CitadelSurface::*;
    let surfaces: Vec<_> = [
        (Gold, [0.92, 0.72, 0.28], 0.16, 0.95),
        (Bronze, [0.38, 0.27, 0.17], 0.36, 0.86),
        (Marble, [0.83, 0.80, 0.74], 0.32, 0.0),
        (Basalt, [0.10, 0.11, 0.13], 0.44, 0.10),
        (Jade, [0.13, 0.50, 0.37], 0.24, 0.06),
        (Limestone, [0.55, 0.52, 0.45], 0.76, 0.0),
        (Porphyry, [0.48, 0.19, 0.17], 0.54, 0.0),
        (Sapphire, [0.12, 0.27, 0.64], 0.20, 0.35),
    ]
    .into_iter()
    .map(|(tag, rgb, r, m)| (tag as usize, rgb, r, m))
    .collect();
    crate::assets::primitives::spawn_surface_palette(
        world,
        "Citadel physical surface palette",
        surfaces.len(),
        &surfaces,
    )
}

/// Cook all 10 Citadel high-precision hard-surface and voxelized botanical `.clod` files
/// (along with their companion `.pages` + `.index` virtual geometry packages and `regions/` `WorldIndex`)
/// into `dir`.
fn cook_all_into(dir: &Path) -> Result<Vec<(String, CookedSummary)>> {
    std::fs::create_dir_all(dir)?;
    let mut records = Vec::new();

    for (file, mesh) in [
        ("astral_spire.clod", monuments::build_astral_spire()),
        ("corinthian_arch.clod", monuments::build_corinthian_arch()),
        ("runic_obelisk.clod", monuments::build_runic_obelisk()),
        ("sanctuary_shrine.clod", monuments::build_sanctuary_shrine()),
        ("relief_medallion.clod", monuments::build_relief_medallion()),
    ] {
        let summary = archive::cook_and_save(&dir.join(file), mesh, None, true)?;
        records.push((file.to_owned(), summary));
    }

    let (banyan_wood, banyan_leaves, banyan_bones) = botanical::build_sacred_banyan(0x9a37_5c11);
    let banyan_wood_rig = crate::assets::foliage::rig(&banyan_wood, &banyan_bones, None);
    let banyan_leaf_rig = crate::assets::foliage::rig(&banyan_leaves, &banyan_bones, Some(0.32));
    records.push((
        "sacred_banyan_wood.clod".into(),
        archive::cook_and_save(
            &dir.join("sacred_banyan_wood.clod"),
            banyan_wood,
            Some(banyan_wood_rig),
            false,
        )?,
    ));
    records.push((
        "sacred_banyan_canopy.clod".into(),
        archive::cook_and_save(
            &dir.join("sacred_banyan_canopy.clod"),
            banyan_leaves,
            Some(banyan_leaf_rig),
            false,
        )?,
    ));

    let (pine_wood, pine_leaves, pine_bones) = botanical::build_imperial_pine(0x4e81_d207);
    let pine_wood_rig = crate::assets::foliage::rig(&pine_wood, &pine_bones, None);
    let pine_leaf_rig = crate::assets::foliage::rig(&pine_leaves, &pine_bones, Some(0.28));
    records.push((
        "imperial_pine_wood.clod".into(),
        archive::cook_and_save(
            &dir.join("imperial_pine_wood.clod"),
            pine_wood,
            Some(pine_wood_rig),
            false,
        )?,
    ));
    records.push((
        "imperial_pine_canopy.clod".into(),
        archive::cook_and_save(
            &dir.join("imperial_pine_canopy.clod"),
            pine_leaves,
            Some(pine_leaf_rig),
            false,
        )?,
    ));

    let (fern_mesh, fern_bones) = botanical::build_blossom_fern(0x7c2b_19e3);
    let fern_rig = crate::assets::foliage::rig(&fern_mesh, &fern_bones, Some(0.15));
    records.push((
        "blossom_fern.clod".into(),
        archive::cook_and_save(
            &dir.join("blossom_fern.clod"),
            fern_mesh,
            Some(fern_rig),
            false,
        )?,
    ));

    let regions_dir = dir.join("regions");
    if regions_dir.exists() {
        let _ = std::fs::remove_dir_all(&regions_dir);
    }
    streaming_assets::open_or_cook_regions(&regions_dir)?;
    Ok(records)
}

/// Load one of the pre-cooked Citadel `.clod` files from `assets/citadel/` (cooking or upgrading
/// on demand if missing or outdated so read-only / fresh checkouts always succeed).
pub fn load_or_cook(rel_path: &str) -> Result<CookedAsset> {
    let path = Path::new(rel_path);
    if path.is_file()
        && let Ok(asset) = archive::load(path)
    {
        return Ok(asset);
    }
    cook_all_into(Path::new(ASSET_DIR))?;
    archive::load(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Entity, Instance, Material, PbrMap};
    use std::sync::Arc;

    #[test]
    fn verify_citadel_asset_library_on_disk() -> Result<()> {
        let files = [
            ASTRAL_SPIRE_CLOD,
            CORINTHIAN_ARCH_CLOD,
            RUNIC_OBELISK_CLOD,
            SANCTUARY_SHRINE_CLOD,
            RELIEF_MEDALLION_CLOD,
            SACRED_BANYAN_WOOD_CLOD,
            SACRED_BANYAN_CANOPY_CLOD,
            IMPERIAL_PINE_WOOD_CLOD,
            IMPERIAL_PINE_CANOPY_CLOD,
            BLOSSOM_FERN_CLOD,
        ];
        let mut world = World::default();
        let palette = spawn_surface_palette(&mut world);
        let monument_mat = world.spawn(Entity {
            name: "Monument material".into(),
            material: Some(Box::new(Material {
                pbr_map: Some(PbrMap::SurfacePalette(palette)),
                ..Default::default()
            })),
            ..Default::default()
        });
        let leaf_mat = world.spawn(Entity {
            name: "Leaf material".into(),
            material: Some(Box::new(Material::default())),
            ..Default::default()
        });

        let mut total_streamed_units = 0usize;
        let mut total_streamed_pages = 0u32;
        for rel in files {
            let loaded = load_or_cook(rel)?;
            let summary = &loaded.summary;
            assert!(summary.vertices > 0 && summary.triangles > 0 && summary.meshlets > 0);
            if rel.contains("canopy") || rel.contains("fern") {
                assert!(
                    summary.voxel_clusters > 0 && summary.voxel_replacements > 0,
                    "expected 4x4x4 voxel bricks in {rel}"
                );
            }
            total_streamed_units += summary.streamed_units;
            total_streamed_pages += summary.streamed_pages;
            let mat = if summary.plant_bones == 0 {
                monument_mat
            } else {
                leaf_mat
            };
            let mesh_id = loaded.spawn_into(&mut world, rel);
            world.spawn(Entity {
                instance: Some(Instance::new(mesh_id, Some(mat))),
                ..Default::default()
            });
        }
        assert!(
            total_streamed_units > 10 && total_streamed_pages > 10,
            "expected virtual-paged .clod packages in assets/citadel"
        );
        let regions =
            streaming_assets::open_or_cook_regions(Path::new(streaming_assets::REGIONS_DIR))?;
        assert!(regions.placements() > 5000);
        world.regions = Some(Arc::new(regions));
        world.validate()?;
        Ok(())
    }
}
