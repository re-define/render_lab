//! Emerald Sanctuary Highlands (`highlands`): an 8.2 km × 4.1 km seamless multi-biome world
//! combining persistent Cluster-LOD mountain/lake terrain, `640 m` regional streaming + `2.8 km`
//! HLOD silhouettes, high-poly `.clod` monuments & 871k-tri Dragon Guardians, hybrid triangle +
//! `4×4×4` voxel botanical groves with GPU wind, ~5,200 walkers + 8 GPU-skinned wardens,
//! ~900 interactive roadside crates, 9 perpetual kinetic cascade plazas (162 dynamic rigid bodies,
//! 36 reactive springs, 18 turntables), and 24 keyframe-animated windmills.
mod cells;
mod scans;
pub use scans::cook_assets;
mod far;
mod kinetics;
mod scenery;
pub(crate) mod terrain;
pub mod tour;

pub use tour::camera;

use super::{
    assembly::Registration,
    windward::{
        self, coast,
        residents::{cargo, crowd},
    },
};
use crate::experiments::{
    citadel::assets as heritage,
    shared_assets::{load_or_cook_basalt_ridge, spawn_scan},
};
use crate::{
    assets::{
        primitives::{
            self, BASALT_ARCHIVE_URI, spawn_material, spawn_mesh, stone_pattern, surface_texture,
            taper,
        },
        spawn_image_texture,
    },
    movement::{character::CharacterBody, linear::LinearBody},
    physics::{ANGULAR_BODY, AngularBody, BoxCollider, COLLIDER},
    render::{
        CameraRoute,
        clusters::{self, RegionClusterBinding, StreamBudgetConfig},
        lighting::shadows::{REGIONAL_VSM, RegionalVsmSettings},
        post,
    },
    scene::{
        Entity, GiHitMaterial, GiHitModel, GiTexture, Id, Instance, Light, Material, MotionPolicy,
        PbrMap, Shading, World,
        regions::{Prototype, WorldIndex},
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::{path::Path, sync::Arc};

pub const SETTING: &str = "lab.highlands";
const CARGO_TAG: Id = 0x484C_0001;

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Settings {
    pub origin: [i64; 2],
    pub length_cells: u32,
    pub half_width_cells: i64,
    pub sector_cells: u16,
    pub terrain_sector_cells: u16,
    pub startup_refinement_frames: u16,
    pub visual_radius: f32,
    pub prefetch_margin: f32,
    pub haze: clusters::plant::DistanceHaze,
    pub walk_speed_m_s: f32,
    pub tour_seconds: f32,
    pub road_walkers_per_cell: u32,
    pub shadow_finest_page_metres: f32,
    pub shadow_silhouette_triangles: usize,
    pub cluster_pages: StreamBudgetConfig,
}

impl Settings {
    fn validate(self) -> Result<()> {
        self.haze.validate()?;
        self.cluster_pages.validate()?;
        ensure!(
            (64..=2048).contains(&self.length_cells)
                && (8..=128).contains(&self.terrain_sector_cells)
                && (6..=32).contains(&self.half_width_cells)
                && self.sector_cells.is_power_of_two()
                && self.sector_cells <= 64
                && self.road_walkers_per_cell <= 32
                && self.walk_speed_m_s > 0.
                && self.tour_seconds > 0.
                && self.shadow_finest_page_metres > 0.
                && (8..=4096).contains(&self.shadow_silhouette_triangles),
            "invalid highlands settings"
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
pub(crate) enum Form {
    Deck,
    Terrace,
    Curb,
    Basalt,
    Spire,
    JadeSpire,
    Arch,
    Obelisk,
    JadeObelisk,
    Shrine,
    JadeShrine,
    Medallion,
    PineWood,
    PineLeaves,
    BanyanWood,
    BanyanLeaves,
    Fern,
    Chalet,
    TimberHall,
    BellTower,
    Market,
    Goods,
    Courtyard,
    Scrub,
    Pavilion,
    Boulder,
    Stump,
}

fn terrain_tag(tag: Id) -> bool {
    [Form::Deck, Form::Terrace, Form::Curb]
        .into_iter()
        .any(|f| tag == f as Id + 1)
}

pub(super) const MODULE: Registration = Registration {
    key: SETTING,
    root_writers: &[],
    restore: Some(restore),
    install: |w, a| {
        let cfg: Settings = serde_json::from_value(
            w.first_raw_component(SETTING)
                .context("missing highlands settings")?
                .1
                .clone(),
        )?;
        cfg.validate()?;
        crowd::install(&mut a.schedule)?;
        kinetics::install(&mut a.schedule)?;
        a.camera = Some(camera(0.));
        a.camera_route = Some(CameraRoute {
            seconds: cfg.tour_seconds,
            sample: camera,
        });
        Ok(())
    },
};

fn restore(w: &mut World) -> Result<()> {
    crowd::register_proxy_motion(w);
    kinetics::restore_components(w)
}

pub fn scene() -> Result<World> {
    let cfg: Settings = crate::config::module(
        "highlands.json",
        include_str!("../../config/highlands.json"),
    )?;
    cfg.validate()?;
    build(cfg, &crate::assets::cache_dir().join("highlands"))
}

fn spawn_clod(w: &mut World, path: &str, name: &str) -> Result<Id> {
    Ok(heritage::load_or_cook(path)?.spawn_archived(w, name, path))
}

fn build(cfg: Settings, dir: &Path) -> Result<World> {
    std::fs::create_dir_all(dir)?;
    let mut w = World::default();
    w.region_origin = cfg.origin;
    crowd::register_proxy_motion(&mut w);
    w.spawn(Entity {
        name: "Emerald Sanctuary Highlands".into(),
        components: [(SETTING.into(), serde_json::to_value(cfg)?)].into(),
        ..Default::default()
    });

    // Shared textured & palette materials.
    let mut cube_src = primitives::cube();
    cube_src.uv = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].repeat(6);
    let cube = spawn_mesh(&mut w, "Highland masonry block", cube_src);
    let roof_mesh = spawn_mesh(&mut w, "Highland pavilion roof", taper(0.08));
    let basalt_mesh = load_or_cook_basalt_ridge()?.spawn_archived(
        &mut w,
        "Stratified alpine basalt",
        BASALT_ARCHIVE_URI,
    );

    let road_mat = spawn_material(&mut w, "Pilgrim granite sets", [0.76, 0.76, 0.70], 0., 0.80);
    surface_texture(&mut w, road_mat, "Staggered granite pavers", stone_pattern);

    let rock_tex = spawn_image_texture(
        &mut w,
        "Highland alpine cliff texture",
        "assets/environments/rock_face_03_diff_1k.jpg",
    )?;
    let meadow_mat = w.spawn(Entity {
        name: "Highland emerald meadow".into(),
        material: Some(Box::new(Material {
            shading: Shading::Custom("Meadow ground".into()),
            base_color: [0.24, 0.42, 0.15, 1.0],
            roughness: 0.93,
            metallic: 0.0,
            ..Default::default()
        })),
        ..Default::default()
    });
    let cliff_mat = w.spawn(Entity {
        name: "Highland granite cliff".into(),
        material: Some(Box::new(Material {
            base_color: [0.80, 0.79, 0.76, 1.0],
            roughness: 0.84,
            metallic: 0.02,
            texture: Some(rock_tex),
            ..Default::default()
        })),
        ..Default::default()
    });
    let plaza_stone = w.spawn(Entity {
        name: "Sanctuary carved limestone".into(),
        material: Some(Box::new(Material {
            base_color: [0.92, 0.89, 0.82, 1.0],
            roughness: 0.74,
            metallic: 0.0,
            texture: Some(rock_tex),
            ..Default::default()
        })),
        ..Default::default()
    });

    let lake_mat = spawn_material(
        &mut w,
        "Emerald alpine lake",
        [0.05, 0.36, 0.44],
        0.22,
        0.16,
    );
    surface_texture(&mut w, lake_mat, "Mountain lake ripples", |u, v| {
        let a = std::f32::consts::TAU;
        let swell = (a * (9. * u + 23. * v) + 1.8 * (a * (3. * v - u)).sin()).sin();
        let glint = swell.max(0.).powf(9.) * (a * (4. * u - v)).cos().max(0.);
        [
            92. + swell * 8. + glint * 88.,
            168. + swell * 10. + glint * 62.,
            178. + swell * 11. + glint * 68.,
        ]
        .map(|v| v as u8)
    });

    let ivory_mat = spawn_material(
        &mut w,
        "Carved curb limewash",
        [0.91, 0.85, 0.68],
        0.03,
        0.62,
    );
    let basalt_mat = spawn_material(
        &mut w,
        "Weathered alpine basalt",
        [0.25, 0.30, 0.29],
        0.0,
        0.84,
    );
    let copper_mat = spawn_material(
        &mut w,
        "Burnished pavilion copper",
        [0.76, 0.28, 0.12],
        0.42,
        0.42,
    );
    let wood_mat = w.spawn(Entity {
        name: "Ancient conifer bark".into(),
        material: Some(Box::new(Material {
            shading: Shading::Custom("Tree bark".into()),
            base_color: [0.30, 0.21, 0.14, 1.0],
            roughness: 0.90,
            metallic: 0.0,
            ..Default::default()
        })),
        ..Default::default()
    });
    let foliage_mat = |w: &mut World, name: &str, rgb: [f32; 3]| {
        w.spawn(Entity {
            name: name.into(),
            material: Some(Box::new(Material {
                shading: Shading::Custom("Vegetation pixels".into()),
                base_color: [rgb[0], rgb[1], rgb[2], 1.0],
                roughness: 0.88,
                metallic: 0.0,
                gi_hit: GiHitMaterial {
                    two_sided: true,
                    model: GiHitModel::ThinFoliage,
                    reflectance: Some(rgb),
                    texture: GiTexture::Constant,
                    ..Default::default()
                },
                ..Default::default()
            })),
            ..Default::default()
        })
    };
    let pine_leaf_mat = foliage_mat(&mut w, "Highland pine needles", [0.11, 0.29, 0.15]);
    let banyan_leaf_mat = foliage_mat(&mut w, "Sanctuary banyan canopy", [0.20, 0.39, 0.13]);
    let fern_mat = foliage_mat(&mut w, "Lakeshore blossom fern", [0.24, 0.45, 0.16]);

    let citadel_palette = heritage::spawn_surface_palette(&mut w);
    let monument_pbr = w.spawn(Entity {
        name: "Sanctuary marble & gilded bronze".into(),
        material: Some(Box::new(Material {
            shading: Shading::Pbr,
            base_color: [1.; 4],
            pbr_map: Some(PbrMap::SurfacePalette(citadel_palette)),
            ..Default::default()
        })),
        ..Default::default()
    });
    let monument_toon = w.spawn(Entity {
        name: "Sanctuary imperial jade Toon".into(),
        material: Some(Box::new(Material {
            shading: Shading::Toon,
            base_color: [0.35, 0.92, 0.72, 1.0],
            pbr_map: Some(PbrMap::SurfacePalette(citadel_palette)),
            ..Default::default()
        })),
        ..Default::default()
    });

    let harbor_palette = coast::buildings::palette(&mut w);
    let village_mat = w.spawn(Entity {
        name: "Alpine timber, slate & plaster".into(),
        material: Some(Box::new(Material {
            base_color: [1.; 4],
            pbr_map: Some(PbrMap::SurfacePalette(harbor_palette)),
            ..Default::default()
        })),
        ..Default::default()
    });

    // High-precision pre-cooked `.clod` monuments & hybrid-voxel trees.
    let spire = spawn_clod(
        &mut w,
        heritage::ASTRAL_SPIRE_CLOD,
        "Astral Armillary Spire",
    )?;
    let arch = spawn_clod(&mut w, heritage::CORINTHIAN_ARCH_CLOD, "Corinthian Arch")?;
    let obelisk = spawn_clod(
        &mut w,
        heritage::RUNIC_OBELISK_CLOD,
        "Helical Runic Obelisk",
    )?;
    let shrine = spawn_clod(&mut w, heritage::SANCTUARY_SHRINE_CLOD, "Sanctuary Shrine")?;
    let medallion = spawn_clod(&mut w, heritage::RELIEF_MEDALLION_CLOD, "Relief Medallion")?;
    let pine_wood = spawn_clod(
        &mut w,
        heritage::IMPERIAL_PINE_WOOD_CLOD,
        "Imperial Pine Wood",
    )?;
    let pine_leaves = spawn_clod(
        &mut w,
        heritage::IMPERIAL_PINE_CANOPY_CLOD,
        "Imperial Pine Canopy",
    )?;
    let banyan_wood = spawn_clod(
        &mut w,
        heritage::SACRED_BANYAN_WOOD_CLOD,
        "Sacred Banyan Wood",
    )?;
    let banyan_leaves = spawn_clod(
        &mut w,
        heritage::SACRED_BANYAN_CANOPY_CLOD,
        "Sacred Banyan Canopy",
    )?;
    let fern = spawn_clod(&mut w, heritage::BLOSSOM_FERN_CLOD, "Blossom Fern")?;

    let chalet = spawn_mesh(
        &mut w,
        "Alpine limewashed chalet",
        coast::buildings::house(false),
    );
    let timber_hall = spawn_mesh(
        &mut w,
        "Alpine timber guildhall",
        coast::buildings::house(true),
    );
    let bell_tower = spawn_mesh(
        &mut w,
        "Village clock & bell tower",
        coast::buildings::bell_tower(),
    );
    let market = spawn_mesh(&mut w, "Roadside market awning", coast::buildings::market());
    let goods = spawn_mesh(&mut w, "Market barrels & crates", coast::buildings::goods());
    let courtyard = spawn_mesh(
        &mut w,
        "Cobblestone village lane",
        coast::buildings::courtyard(),
    );
    let scrub = spawn_mesh(
        &mut w,
        "Alpine heath & limestone",
        coast::buildings::scrub(),
    );

    // Prototype slots follow Form order.
    let static_bindings = vec![
        (cube, road_mat),                 // 0: Deck
        (cube, plaza_stone),              // 1: Terrace
        (cube, ivory_mat),                // 2: Curb
        (basalt_mesh, basalt_mat),        // 3: Basalt
        (spire, monument_pbr),            // 4: Spire
        (spire, monument_toon),           // 5: JadeSpire
        (arch, monument_pbr),             // 6: Arch
        (obelisk, monument_pbr),          // 7: Obelisk
        (obelisk, monument_toon),         // 8: JadeObelisk
        (shrine, monument_pbr),           // 9: Shrine
        (shrine, monument_toon),          // 10: JadeShrine
        (medallion, monument_pbr),        // 11: Medallion
        (pine_wood, wood_mat),            // 12: PineWood
        (pine_leaves, pine_leaf_mat),     // 13: PineLeaves
        (banyan_wood, wood_mat),          // 14: BanyanWood
        (banyan_leaves, banyan_leaf_mat), // 15: BanyanLeaves
        (fern, fern_mat),                 // 16: Fern
        (chalet, village_mat),            // 17: Chalet
        (timber_hall, village_mat),       // 18: TimberHall
        (bell_tower, village_mat),        // 19: BellTower
        (market, village_mat),            // 20: Market
        (goods, village_mat),             // 21: Goods
        (courtyard, village_mat),         // 22: Courtyard
        (scrub, village_mat),             // 23: Scrub
        (roof_mesh, copper_mat),          // 24: Pavilion
        spawn_scan(&mut w, "boulder_01")?,
        spawn_scan(&mut w, "tree_stump_01")?,
    ];

    // Persistent Cluster-LOD mountain/lake terrain districts + water + kinetic plazas + windmills.
    let water_mesh = terrain::water_mesh(&mut w);
    let horizon_road = far::road_mesh(&mut w, &cfg);
    let kinetic_cluster_meshes = kinetics::spawn_all(&mut w, &cfg, plaza_stone, monument_pbr)?;

    let (crate_mesh, crate_mat) = cargo::build(&mut w);
    let mut region_bindings: Vec<RegionClusterBinding> = static_bindings
        .iter()
        .enumerate()
        .map(|(i, &(m, mat))| {
            let tag = i as u64 + 1;
            RegionClusterBinding {
                tag,
                mesh: m,
                material: mat,
                cast_shadows: !terrain_tag(tag),
            }
        })
        .collect();
    region_bindings.push(RegionClusterBinding::new(CARGO_TAG, crate_mesh, crate_mat));
    let crowd_meshes = crowd::build_assets(&mut w, &mut region_bindings);

    let binding_entity = w.spawn(Entity {
        name: "Highland region bindings & crowd counter".into(),
        ..Default::default()
    });
    w.set_typed_component(
        binding_entity,
        clusters::COUNTED_REGION_TAGS,
        crowd::TAG_RANGE,
    );
    clusters::set_region_bindings(&mut w, &region_bindings)?;
    clusters::set_stream_budget(&mut w, cfg.cluster_pages)?;

    // Tight sub-pixel Cluster-LOD error (`0.35 px`), TAA, Regional Sun VSM & atmospheric perspective.
    w.spawn(Entity {
        name: "Highland wind & mountain haze".into(),
        components: [
            (clusters::SETTING.into(), 0.35f64.into()),
            (post::POST_MODE.into(), "taa".into()),
            (
                REGIONAL_VSM.into(),
                serde_json::to_value(RegionalVsmSettings {
                    finest_page_metres: cfg.shadow_finest_page_metres,
                    silhouette_triangles: cfg.shadow_silhouette_triangles,
                })?,
            ),
            (
                clusters::plant::PLANT_SETTING.into(),
                serde_json::to_value(clusters::plant::PlantSettings {
                    pixels: 0.50,
                    wind: 1.05,
                    haze: Some(cfg.haze),
                    preset: clusters::plant::AtmospherePreset::Meadow,
                    ..Default::default()
                })?,
            ),
        ]
        .into(),
        ..Default::default()
    });

    // Interactive streamed prototypes (Deck, Terrace, Highway Walkers, Plaza Walkers, Dynamic Crates).
    let collider_proto = |name: &str| -> Result<Entity> {
        Ok(Entity {
            name: name.into(),
            components: [
                (
                    COLLIDER.into(),
                    serde_json::to_value(BoxCollider::default())?,
                ),
                (
                    crate::scene::MOTION_POLICY.into(),
                    serde_json::to_value(MotionPolicy::FIXED_COLLIDER)?,
                ),
            ]
            .into(),
            ..Default::default()
        })
    };
    let deck_proto = collider_proto("Streamed granite road slab")?;
    let terrace_proto = collider_proto("Streamed sanctuary terrace slab")?;
    let mut prototypes: Vec<Prototype> = static_bindings
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let interactive = i == Form::Deck as usize || i == Form::Terrace as usize;
            let entity = if i == Form::Deck as usize {
                deck_proto.clone()
            } else if i == Form::Terrace as usize {
                terrace_proto.clone()
            } else {
                Entity::default()
            };
            Prototype {
                mesh: i as u64 + 1,
                interactive,
                entity,
            }
        })
        .collect();

    let road_crowd_base = crowd::push_prototypes(&mut prototypes, [1.05, 1.85], 24.0)?;
    let plaza_crowd_base = crowd::push_prototypes(&mut prototypes, [0.75, 1.35], 7.5)?;

    let gravity = crate::config::simulation::physics().gravity_m_s2;
    let cargo_mass = 6.2f32;
    let cargo_proto = u32::try_from(prototypes.len())?;
    prototypes.push(Prototype {
        mesh: CARGO_TAG,
        interactive: true,
        entity: Entity {
            name: "Roadside market crate".into(),
            instance: Some(Instance::new(crate_mesh, Some(crate_mat))),
            components: [
                (windward::residents::CARGO.into(), true.into()),
                (
                    COLLIDER.into(),
                    serde_json::to_value(BoxCollider::default())?,
                ),
                (
                    crate::movement::linear::LINEAR_BODY.into(),
                    serde_json::to_value(LinearBody {
                        mass: cargo_mass,
                        acceleration: Vec3::NEG_Y * gravity,
                        restitution: 0.24,
                        ..Default::default()
                    })?,
                ),
                (
                    ANGULAR_BODY.into(),
                    serde_json::to_value(AngularBody {
                        inertia: Vec3::splat(cargo_mass / 6.),
                        momentum: Vec3::ZERO,
                        torque: Vec3::ZERO,
                    })?,
                ),
                (
                    crate::scene::MOTION_POLICY.into(),
                    serde_json::to_value(MotionPolicy::DYNAMIC)?,
                ),
            ]
            .into(),
            ..Default::default()
        },
    });

    let recipe = serde_json::to_vec(&(cfg, &prototypes, terrain::TERRAIN_VERSION))?;
    let index_dir = dir.join(crate::assets::key_name(&crate::assets::content_key(
        "highlands-cells",
        10,
        &recipe,
    )));
    let mut index = WorldIndex::open_or_cook_with_interest(
        &index_dir,
        cfg.visual_radius,
        cfg.prefetch_margin,
        |cook_dir| {
            let mut auth = cells::Authoring {
                origin: cfg.origin,
                length_cells: cfg.length_cells,
                half_width_cells: cfg.half_width_cells,
                road_crowd_base,
                plaza_crowd_base,
                cargo_proto,
                cargo_tag: CARGO_TAG,
                prototype_tags: prototypes.iter().map(|p| p.mesh).collect(),
                next_key: 1_000,
                rows: Vec::new(),
                coarse: Default::default(),
            };
            cells::populate_world(&mut auth, &cfg)?;
            terrain::cook_contacts(&cfg, cook_dir, &mut prototypes, &mut auth.rows)?;
            let mut cooked = WorldIndex::cook_with_sector_size(
                cook_dir,
                prototypes,
                auth.rows,
                cfg.sector_cells,
            )?;
            // Couriers carry their parcel across cell changes and release it with their placement.
            for variant in (3..crowd::VARIANTS).step_by(4) {
                cooked.set_owned_members(
                    road_crowd_base + variant,
                    vec![Entity {
                        name: "Courier parcel".into(),
                        local: Mat4::from_scale_rotation_translation(
                            Vec3::new(0.23, 0.26, 0.18),
                            glam::Quat::IDENTITY,
                            Vec3::new(0.12, 1.05, -0.2),
                        ),
                        instance: Some(Instance::new(crate_mesh, Some(crate_mat))),
                        ..Default::default()
                    }],
                )?;
            }
            for (cell, parts) in auth.coarse {
                cooked.set_cell_proxies_identified(cell, parts)?;
            }
            let mut scenery =
                terrain::cook_visuals(&cfg, cook_dir, meadow_mat, cliff_mat, water_mesh, lake_mat)?;
            scenery.extend(far::cook(
                &w,
                &cfg,
                cook_dir,
                &static_bindings,
                &cooked,
                village_mat,
                pine_leaf_mat,
                horizon_road,
            )?);
            cooked.set_visual_sectors((cfg.haze.end_m * 1.65).max(2800.), scenery)?;
            cooked.package_coarse_geometry()?;
            Ok(cooked)
        },
    )?;
    index.startup_refinement_frames = cfg.startup_refinement_frames;
    w.regions = Some(Arc::new(index));

    // Controllable Pilgrim Explorer character on the roadside promenade near the tour start.
    let spawn_at = Vec3::new(552., 0.05, 9.2);
    let explorer_rig = crate::experiments::worker_rig::build(&mut w)?;
    let explorer = w.spawn(Entity {
        name: "Highland explorer".into(),
        local: Mat4::from_translation(spawn_at),
        instance: Some(Instance::new(
            explorer_rig.rest_mesh,
            Some(explorer_rig.material),
        )),
        ..Default::default()
    });
    w.set_character_body(explorer, CharacterBody::new(spawn_at))?;
    w.set_motion_policy(explorer, MotionPolicy::DYNAMIC)?;
    w.enable_character_control(explorer, cfg.walk_speed_m_s)?;
    w.select_control_target(Some(explorer));

    // Golden-hour afternoon sun casting crisp VSM shadows across the valley.
    w.spawn(Entity {
        name: "Highland golden-hour sun".into(),
        local: Light::aiming(Vec3::new(-0.36, -0.70, 0.61))?,
        light: Some(Box::new(Light::directional([1.0, 0.92, 0.79], 2.55))),
        ..Default::default()
    });

    let non_clod = [
        cube,
        roof_mesh,
        chalet,
        timber_hall,
        bell_tower,
        market,
        goods,
        courtyard,
        scrub,
        crate_mesh,
    ];
    clusters::prepare_selected(&mut w, |id, _| {
        non_clod.contains(&id) || kinetic_cluster_meshes.contains(&id) || crowd_meshes.contains(&id)
    })?;
    w.validate()?;
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{experiments::assembly::SceneConfiguration, scene::regions::Residency};

    #[test]
    fn highlands_builds_streams_crowds_and_steps_physics_cleanly() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg: Settings = serde_json::from_str(include_str!("../../config/highlands.json"))?;
        // Use a compact 64-cell slice (2 km) for the fast unit test while exercising all systems.
        cfg.length_cells = 64;
        cfg.half_width_cells = 10;
        let world = build(cfg, dir.path())?;
        let index = world.regions.as_ref().unwrap();
        assert!(
            index.placements() > 6_000,
            "expected rich placement density, got {}",
            index.placements()
        );
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut systems = SceneConfiguration::prepare(&world, &pool, Default::default())?;
        let mut residency = Residency::open(&world)?.unwrap();
        let mut world = Arc::new(world);
        for _ in 0..24 {
            let eye = camera(0.05).eye();
            residency.advance_drivers(
                Arc::make_mut(&mut world),
                &[eye],
                &systems.movement,
                1. / 60.,
            )?;
            systems.schedule.tick(&mut world, 1. / 60., &pool)?;
            residency.complete_actor_step(Arc::make_mut(&mut world));
            std::thread::yield_now();
        }
        assert!(residency.page_errors().next().is_none());
        Ok(())
    }
}
