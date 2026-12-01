//! Materials spanning all 6 shading models in the Citadel flagship scene.
use crate::{
    assets::citadel::spawn_surface_palette,
    scene::{
        Entity, GiHitMaterial, GiHitModel, GiTexture, Id, Material, PbrMap, Shading, Texture, World,
    },
};
use anyhow::Result;
use std::sync::Arc;

pub(super) struct CitadelMaterials {
    pub monument_pbr: Id,
    pub monument_toon: Id,
    pub dragon_bronze: Id,
    pub dragon_jade: Id,
    pub banyan_bark: Id,
    pub banyan_foliage: Id,
    pub pine_bark: Id,
    pub pine_foliage: Id,
    pub fern_foliage: Id,
    pub terrain_soil: Id,
    pub plaza_stone: Id,
    pub emitter_amber: Id,
    pub emitter_cyan: Id,
}

pub(super) fn spawn_materials(w: &mut World) -> Result<CitadelMaterials> {
    let palette = spawn_surface_palette(w);
    let monument_pbr = w.spawn(Entity {
        name: "Citadel monument PBR palette".into(),
        material: Some(Material {
            shading: Shading::Pbr,
            base_color: [1.0; 4],
            metallic: 1.0,
            roughness: 1.0,
            pbr_map: Some(PbrMap::SurfacePalette(palette)),
            gi_hit: GiHitMaterial {
                reflectance: Some([0.58, 0.54, 0.46]),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    });
    let monument_toon = w.spawn(Entity {
        name: "Citadel imperial jade Toon palette".into(),
        material: Some(Material {
            shading: Shading::Toon,
            base_color: [1.0; 4],
            metallic: 1.0,
            roughness: 1.0,
            pbr_map: Some(PbrMap::SurfacePalette(palette)),
            gi_hit: GiHitMaterial {
                reflectance: Some([0.16, 0.56, 0.40]),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    });
    let dragon_bronze = w.spawn(Entity {
        name: "Guardian gilded bronze PBR".into(),
        material: Some(Material {
            shading: Shading::Pbr,
            base_color: [0.88, 0.66, 0.28, 1.0],
            metallic: 0.90,
            roughness: 0.24,
            gi_hit: GiHitMaterial {
                reflectance: Some([0.72, 0.52, 0.22]),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    });
    let dragon_jade = w.spawn(Entity {
        name: "Guardian imperial jade Toon".into(),
        material: Some(Material {
            shading: Shading::Toon,
            base_color: [0.14, 0.68, 0.48, 1.0],
            metallic: 0.08,
            roughness: 0.26,
            gi_hit: GiHitMaterial {
                reflectance: Some([0.14, 0.58, 0.40]),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    });

    let banyan_foliage = gi_plant_material(w, "Sacred banyan canopy", [0.16, 0.34, 0.10], true);
    let pine_foliage = gi_plant_material(w, "Imperial pine needles", [0.10, 0.25, 0.08], true);
    let fern_foliage = gi_plant_material(w, "Blossom fern fronds", [0.22, 0.40, 0.14], true);
    let banyan_bark = gi_plant_material(w, "Sacred banyan bark", [0.36, 0.28, 0.21], false);
    let pine_bark = gi_plant_material(w, "Imperial pine bark", [0.30, 0.20, 0.14], false);

    let rock_tex = load_jpeg_texture(
        w,
        "Citadel limestone texture",
        "assets/environments/rock_face_03_diff_1k.jpg",
    )?;
    let soil_tex = load_jpeg_texture(
        w,
        "Citadel woodland terrain texture",
        "assets/environments/rocky_terrain_diff_1k.jpg",
    )?;
    let terrain_soil = w.spawn(Entity {
        name: "Citadel outer woodland terrain".into(),
        material: Some(Material {
            shading: Shading::Custom("GI woodland soil".into()),
            base_color: [1.0; 4],
            roughness: 0.94,
            metallic: 0.0,
            texture: Some(soil_tex),
            gi_hit: GiHitMaterial {
                reflectance: Some([0.22, 0.25, 0.12]),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    });
    let plaza_stone = w.spawn(Entity {
        name: "Citadel carved limestone terrace".into(),
        material: Some(Material {
            shading: Shading::Custom("GI limestone".into()),
            base_color: [0.94, 0.91, 0.85, 1.0],
            roughness: 0.76,
            metallic: 0.0,
            texture: Some(rock_tex),
            gi_hit: GiHitMaterial {
                reflectance: Some([0.52, 0.49, 0.43]),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    });
    let emitter_amber = emitter_material(w, "Amber astral beacon", [1.0, 0.66, 0.22]);
    let emitter_cyan = emitter_material(w, "Cyan runic crystal", [0.22, 0.82, 1.0]);

    Ok(CitadelMaterials {
        monument_pbr,
        monument_toon,
        dragon_bronze,
        dragon_jade,
        banyan_bark,
        banyan_foliage,
        pine_bark,
        pine_foliage,
        fern_foliage,
        terrain_soil,
        plaza_stone,
        emitter_amber,
        emitter_cyan,
    })
}

pub(super) fn gi_plant_material(w: &mut World, name: &str, tint: [f32; 3], is_foliage: bool) -> Id {
    let shader = if is_foliage { "GI foliage" } else { "GI bark" };
    w.spawn(Entity {
        name: name.into(),
        material: Some(Material {
            shading: Shading::Custom(shader.into()),
            base_color: [tint[0], tint[1], tint[2], 1.0],
            roughness: 0.92,
            metallic: 0.0,
            gi_hit: GiHitMaterial {
                two_sided: is_foliage,
                model: if is_foliage {
                    GiHitModel::ThinFoliage
                } else {
                    GiHitModel::Diffuse
                },
                reflectance: Some(if is_foliage {
                    [0.24 * tint[0], 0.34 * tint[1], 0.14 * tint[2]]
                } else {
                    [0.26 * tint[0], 0.19 * tint[1], 0.13 * tint[2]]
                }),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    })
}

fn emitter_material(w: &mut World, name: &str, rgb: [f32; 3]) -> Id {
    w.spawn(Entity {
        name: name.into(),
        material: Some(Material {
            shading: Shading::Pbr,
            base_color: [rgb[0], rgb[1], rgb[2], 1.0],
            metallic: 0.0,
            roughness: 0.2,
            gi_hit: GiHitMaterial {
                model: GiHitModel::Unlit,
                reflectance: Some(rgb),
                emission: [rgb[0] * 3.2, rgb[1] * 3.2, rgb[2] * 3.2],
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    })
}

fn load_jpeg_texture(w: &mut World, name: &str, path: &str) -> Result<Id> {
    let img = image::open(path)?.into_rgba8();
    let (width, height) = img.dimensions();
    Ok(w.spawn(Entity {
        name: name.into(),
        texture: Some(Arc::new(Texture {
            width,
            height,
            rgba: img.into_raw(),
        })),
        ..Default::default()
    }))
}
