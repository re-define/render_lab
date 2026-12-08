//! Solstice Atrium: built-from-scratch showcase combining all 7 physical light kinds,
//! hardware Cubemap IBL (procedural atmospheric sky), NVIDIA RTXDI-style ReSTIR DI + NRD ReLAX,
//! GI-1.2 two-bounce indirect diffuse (denoised post-resolve by NRD ReLAX), unified 48B BonePose
//! UE5-style Nanite foliage skeletons, and GPU compute particles via decoupled core engine components.
use super::assembly::Registration;
use crate::{
    assets::{
        foliage::{self, Species},
        primitives::{
            cube, model, spawn_material, spawn_mesh, spawn_solid_material, surface_texture, taper,
        },
    },
    render::{
        Camera, CameraRoute,
        accel::interface::{AccelSettings, SETTING as ACCEL_SETTING},
        clusters::{
            self,
            plant::{AtmospherePreset, FoliageMode, PLANT_SETTING, PlantSettings},
        },
        denoise::{Denoise, DenoiserSettings, SETTING as DENOISER_SETTING},
        features::vegetation::{BARK, PROGRAM as FOLIAGE_PROGRAM},
        lighting::{
            diffuse_gi::{DiffuseGi, DiffuseGiSettings, SETTING as GI_SETTING},
            direct::{DirectSettings, SETTING as DIRECT_SETTING},
            ibl::{self, SETTING as IBL_SETTING},
            restir::{LightSource, RayBackend, Sampling},
        },
        particles::{EmitterShape, PARTICLE_EMITTER, ParticleEmitter, ParticlePreset},
        post::POST_MODE,
    },
    scene::{
        EMITTER, Entity, GiHitMaterial, GiTexture, Id, Instance, Light, LightKind, Material, Mesh,
        PlantGeometry, Shading, World,
    },
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{f32::consts::TAU, sync::Arc};

pub const SETTING: &str = "lab.solstice";

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    tour_seconds: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { tour_seconds: 24. }
    }
}

pub(super) const MODULE: Registration = Registration {
    key: SETTING,
    root_writers: &[],
    restore: None,
    install: |world, a| {
        let cfg: Settings = world
            .first_raw_component(SETTING)
            .map(|(_, v)| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        a.camera = Some(camera(0.));
        a.camera_route = Some(CameraRoute {
            seconds: cfg.tour_seconds.max(4.),
            sample: camera,
        });
        Ok(())
    },
};

/// Smooth architectural showcase camera orbiting the sunlit atrium, astrolabe, colonnade, and grove.
pub fn camera(phase: f32) -> Camera {
    let t = phase.rem_euclid(1.);
    let angle = 0.24 + t * TAU;
    let pitch = 0.20 + 0.06 * (t * TAU * 2.).sin();
    let distance = 13.8 + 1.8 * (t * TAU).cos();
    Camera {
        target: Vec3::new(0.0, 2.2, -1.8),
        distance,
        yaw: angle,
        pitch,
        near_floor: 0.25,
    }
}

fn uv_sphere(rings: u32, segments: u32) -> Mesh {
    let mut mesh = Mesh::default();
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * std::f32::consts::PI;
        let (sin_p, cos_p) = phi.sin_cos();
        for s in 0..=segments {
            let u = s as f32 / segments as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let n = Vec3::new(sin_p * cos_t, cos_p, sin_p * sin_t);
            mesh.positions.push((n * 0.5).into());
            mesh.normals.push(n.into());
            mesh.uv.push([u, v]);
        }
    }
    let stride = segments + 1;
    for r in 0..rings {
        for s in 0..segments {
            let a = r * stride + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            mesh.indices.extend([a, b, c, b, d, c]);
        }
    }
    mesh
}

fn torus(major: f32, minor: f32, major_seg: u32, minor_seg: u32) -> Mesh {
    let mut mesh = Mesh::default();
    for i in 0..=major_seg {
        let u = i as f32 / major_seg as f32;
        let theta = u * TAU;
        let (sin_t, cos_t) = theta.sin_cos();
        let center = Vec3::new(cos_t * major, 0., sin_t * major);
        let radial = Vec3::new(cos_t, 0., sin_t);
        for j in 0..=minor_seg {
            let v = j as f32 / minor_seg as f32;
            let phi = v * TAU;
            let (sin_p, cos_p) = phi.sin_cos();
            let normal = (radial * cos_p + Vec3::Y * sin_p).normalize();
            let pos = center + normal * minor;
            mesh.positions.push(pos.into());
            mesh.normals.push(normal.into());
            mesh.uv.push([u * 4., v]);
        }
    }
    let stride = minor_seg + 1;
    for i in 0..major_seg {
        for j in 0..minor_seg {
            let a = i * stride + j;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            mesh.indices.extend([a, c, b, b, c, d]);
        }
    }
    mesh
}

fn travertine_pattern(u: f32, v: f32) -> [u8; 3] {
    let gx = (u * 16.).fract();
    let gz = (v * 16.).fract();
    let border = gx.min(1. - gx).min(gz.min(1. - gz));
    let grout = (border / 0.032).clamp(0., 1.);
    let tile_x = (u * 16.).floor() as u32;
    let tile_z = (v * 16.).floor() as u32;
    let h = (tile_x.wrapping_mul(374_761_393) ^ tile_z.wrapping_mul(668_265_263))
        .wrapping_mul(1_274_126_177);
    let tone = ((h >> 24) as f32 / 255. - 0.5) * 16.;
    let vein = ((u * 41. + (v * 13.).sin() * 1.4).sin() * 0.5 + 0.5) * 9.;
    let base = 198. + tone + vein;
    [
        ((base + 8.) * grout + 132. * (1. - grout)).clamp(0., 255.) as u8,
        ((base - 2.) * grout + 124. * (1. - grout)).clamp(0., 255.) as u8,
        ((base - 18.) * grout + 112. * (1. - grout)).clamp(0., 255.) as u8,
    ]
}

fn orient_neg_z(direction: Vec3) -> Quat {
    let z = (-direction).normalize();
    let up = if z.y.abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let x = up.cross(z).normalize();
    let y = z.cross(x);
    Quat::from_mat3(&glam::Mat3::from_cols(x, y, z))
}

fn spawn_prop(w: &mut World, name: &str, mesh: Id, mat: Id, xform: Mat4) -> Id {
    w.spawn(Entity {
        name: name.into(),
        local: xform,
        instance: Some(Instance::new(mesh, Some(mat))),
        ..Default::default()
    })
}

fn spawn_emitter_prop(w: &mut World, name: &str, mesh: Id, mat: Id, xform: Mat4) -> Id {
    let mut e = Entity {
        name: name.into(),
        local: xform,
        instance: Some(Instance::new(mesh, Some(mat))),
        ..Default::default()
    };
    e.components.insert(EMITTER.into(), true.into());
    w.spawn(e)
}

fn spawn_emissive_material(w: &mut World, name: &str, emission: [f32; 3]) -> Id {
    let mut mat = Material {
        shading: Shading::Pbr,
        base_color: [0.08, 0.08, 0.08, 1.],
        roughness: 0.2,
        gi_hit: GiHitMaterial {
            reflectance: Some([0.05; 3]),
            emission,
            texture: GiTexture::Constant,
            ..Default::default()
        },
        ..Default::default()
    };
    mat.surface.emission = emission;
    w.spawn(Entity {
        name: name.into(),
        material: Some(Box::new(mat)),
        ..Default::default()
    })
}

fn spawn_foliage_material(w: &mut World, name: &str, rgb: [f32; 3], program: &str) -> Id {
    w.spawn(Entity {
        name: name.into(),
        material: Some(Box::new(Material {
            shading: Shading::Custom(program.into()),
            base_color: [rgb[0], rgb[1], rgb[2], 1.],
            roughness: 0.72,
            gi_hit: GiHitMaterial {
                reflectance: Some(rgb),
                texture: GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        })),
        ..Default::default()
    })
}

fn spawn_plant_mesh(w: &mut World, name: &str, mesh: Mesh, plant: PlantGeometry) -> Id {
    w.spawn(Entity {
        name: name.into(),
        mesh: Some(Arc::new(mesh)),
        plant: Some(Arc::new(plant)),
        ..Default::default()
    })
}

fn spawn_light(w: &mut World, name: &str, pos: Vec3, rotation: Quat, light: Light) -> Id {
    w.spawn(Entity {
        name: name.into(),
        local: Mat4::from_rotation_translation(rotation, pos),
        light: Some(Box::new(light)),
        ..Default::default()
    })
}

/// Build the complete Solstice Atrium showcase scene from scratch.
pub fn scene() -> Result<World> {
    let mut w = World::default();

    // --- Shared procedural meshes ---
    let box_mesh = spawn_mesh(&mut w, "Atrium block", cube());
    let col_mesh = spawn_mesh(&mut w, "Fluted column", taper(0.42));
    let cyl_mesh = spawn_mesh(&mut w, "Cylindrical drum", taper(0.50));
    let sphere_mesh = spawn_mesh(&mut w, "Precision sphere", uv_sphere(24, 36));
    let ring_outer = spawn_mesh(&mut w, "Astrolabe outer ring", torus(1.42, 0.065, 48, 16));
    let ring_inner = spawn_mesh(&mut w, "Astrolabe inner ring", torus(1.06, 0.055, 44, 14));

    // --- Architectural & calibration PBR materials ---
    let travertine = spawn_solid_material(
        &mut w,
        "Travertine plaza",
        Shading::Pbr,
        [0.48, 0.44, 0.38],
        0.0,
        0.54,
    );
    surface_texture(
        &mut w,
        travertine,
        "Travertine tile map",
        travertine_pattern,
    );
    let marble = spawn_solid_material(
        &mut w,
        "Honed limestone",
        Shading::Pbr,
        [0.54, 0.50, 0.45],
        0.0,
        0.36,
    );
    let timber = spawn_solid_material(
        &mut w,
        "Cedar pergola",
        Shading::Pbr,
        [0.24, 0.14, 0.08],
        0.0,
        0.66,
    );
    // Saturated GI-1.2 diffuse color-bleed bounce walls (terracotta west, cobalt east).
    let terracotta = spawn_solid_material(
        &mut w,
        "Terracotta bounce wall",
        Shading::Pbr,
        [0.72, 0.20, 0.08],
        0.0,
        0.84,
    );
    let cobalt = spawn_solid_material(
        &mut w,
        "Cobalt bounce wall",
        Shading::Pbr,
        [0.09, 0.24, 0.68],
        0.0,
        0.84,
    );
    let soil = spawn_solid_material(
        &mut w,
        "Planter soil",
        Shading::Pbr,
        [0.10, 0.07, 0.05],
        0.0,
        0.92,
    );

    // Metallic & dielectric hero IBL + ReSTIR specular showcase materials.
    let mirror_silver = spawn_material(&mut w, "Mirror silver", [0.96, 0.96, 0.98], 1.0, 0.06);
    let polished_gold = spawn_material(&mut w, "Polished gold", [0.98, 0.78, 0.34], 1.0, 0.16);
    let brushed_copper = spawn_material(&mut w, "Brushed copper", [0.92, 0.54, 0.36], 1.0, 0.32);
    let dark_obsidian = spawn_material(&mut w, "Glossy obsidian", [0.05, 0.06, 0.08], 0.0, 0.12);
    let matte_plaster = spawn_solid_material(
        &mut w,
        "Matte plaster",
        Shading::Pbr,
        [0.56, 0.53, 0.49],
        0.0,
        0.86,
    );

    // Emissive fixture shells (marked EMITTER so they do not occlude their own lights).
    let glow_lantern = spawn_emissive_material(&mut w, "Lantern glass", [3.4, 1.9, 0.7]);
    let glow_skylight = spawn_emissive_material(&mut w, "Skylight panel", [1.3, 1.8, 2.5]);
    let glow_warm_box = spawn_emissive_material(&mut w, "Warm lightbox", [2.4, 1.6, 0.85]);
    let glow_tube_warm = spawn_emissive_material(&mut w, "Amber sconce tube", [3.6, 1.7, 0.55]);
    let glow_tube_cool = spawn_emissive_material(&mut w, "Teal sconce tube", [0.65, 2.6, 3.2]);

    // --- 1. Courtyard floor & central stepped sundial dais ---
    spawn_prop(
        &mut w,
        "Atrium courtyard floor",
        box_mesh,
        travertine,
        model(Vec3::new(0., -0.25, 0.), Vec3::new(34., 0.5, 34.)),
    );
    spawn_prop(
        &mut w,
        "Dais lower step",
        cyl_mesh,
        marble,
        model(Vec3::new(0., 0.16, 0.), Vec3::new(6.8, 0.32, 6.8)),
    );
    spawn_prop(
        &mut w,
        "Dais upper plinth",
        cyl_mesh,
        marble,
        model(Vec3::new(0., 0.44, 0.), Vec3::new(4.4, 0.24, 4.4)),
    );
    spawn_prop(
        &mut w,
        "Astrolabe pedestal",
        col_mesh,
        dark_obsidian,
        model(Vec3::new(0., 0.96, 0.), Vec3::new(1.15, 0.82, 1.15)),
    );

    // --- 2. Central metallic Astrolabe / Orrery (Hardware Cubemap IBL + GGX Direct Specular hero) ---
    let core_center = Vec3::new(0., 2.55, 0.);
    spawn_prop(
        &mut w,
        "Astrolabe silver core",
        sphere_mesh,
        mirror_silver,
        model(core_center, Vec3::splat(1.18)),
    );
    spawn_prop(
        &mut w,
        "Astrolabe gold outer ring",
        ring_outer,
        polished_gold,
        Mat4::from_rotation_translation(
            Quat::from_euler(glam::EulerRot::YXZ, 0.45, 0.52, 0.28),
            core_center,
        ),
    );
    spawn_prop(
        &mut w,
        "Astrolabe copper inner ring",
        ring_inner,
        brushed_copper,
        Mat4::from_rotation_translation(
            Quat::from_euler(glam::EulerRot::YXZ, -0.82, -0.68, 0.44),
            core_center,
        ),
    );

    // Material calibration spheres flanking the dais (dielectric <-> metal, smooth <-> rough).
    for (i, (label, mat, x)) in [
        ("Calibration silver", mirror_silver, -3.6),
        ("Calibration gold", polished_gold, -1.8),
        ("Calibration copper", brushed_copper, 1.8),
        ("Calibration obsidian", dark_obsidian, 3.6),
    ]
    .into_iter()
    .enumerate()
    {
        let z = -3.8 - (i % 2) as f32 * 0.5;
        spawn_prop(
            &mut w,
            &format!("{label} plinth"),
            box_mesh,
            marble,
            model(Vec3::new(x, 0.55, z), Vec3::new(0.9, 1.1, 0.9)),
        );
        spawn_prop(
            &mut w,
            label,
            sphere_mesh,
            mat,
            model(Vec3::new(x, 1.52, z), Vec3::splat(0.84)),
        );
    }

    // --- 3. North Colonnade Pavilion + Slatted Pergola Roof + GI Bounce Walls ---
    spawn_prop(
        &mut w,
        "North gallery backdrop",
        box_mesh,
        matte_plaster,
        model(Vec3::new(0., 3.2, -9.2), Vec3::new(16.8, 6.4, 0.6)),
    );
    // Terracotta western alcove wall & Cobalt eastern alcove wall (strong GI-1.2 bounce color bleed).
    spawn_prop(
        &mut w,
        "Terracotta west wall",
        box_mesh,
        terracotta,
        model(Vec3::new(-8.2, 3.2, -4.8), Vec3::new(0.6, 6.4, 8.8)),
    );
    spawn_prop(
        &mut w,
        "Cobalt east wall",
        box_mesh,
        cobalt,
        model(Vec3::new(8.2, 3.2, -4.8), Vec3::new(0.6, 6.4, 8.8)),
    );
    // Colonnade row of 6 columns supporting an architrave & louvered pergola roof.
    for i in 0..6 {
        let x = -7.0 + i as f32 * 2.8;
        spawn_prop(
            &mut w,
            &format!("Colonnade column {i}"),
            col_mesh,
            marble,
            model(Vec3::new(x, 2.9, -1.8), Vec3::new(0.62, 5.8, 0.62)),
        );
    }
    spawn_prop(
        &mut w,
        "North architrave front",
        box_mesh,
        marble,
        model(Vec3::new(0., 6.05, -1.8), Vec3::new(17.2, 0.55, 0.85)),
    );
    spawn_prop(
        &mut w,
        "North architrave back",
        box_mesh,
        marble,
        model(Vec3::new(0., 6.05, -8.8), Vec3::new(17.2, 0.55, 0.85)),
    );
    // Slatted cedar pergola louvers casting crisp directional + area shadows into the gallery.
    for i in 0..13 {
        let x = -7.2 + i as f32 * 1.2;
        spawn_prop(
            &mut w,
            &format!("Pergola louver {i}"),
            box_mesh,
            timber,
            model(Vec3::new(x, 6.38, -5.3), Vec3::new(0.24, 0.28, 7.6)),
        );
    }

    // --- 4. Unified UE5-Style Nanite Foliage Skeleton Grove (Shared Species Wind Pose Bank) ---
    let mut tree_parts = Vec::new();
    for (name, species, seed, leaf_rgb, bark_rgb, cell) in [
        (
            "Solstice Oak",
            Species::Oak,
            0x5015_u32,
            [0.16, 0.30, 0.11],
            [0.22, 0.16, 0.11],
            0.58,
        ),
        (
            "Solstice Birch",
            Species::Birch,
            0x5015_u32 + 193,
            [0.24, 0.35, 0.13],
            [0.74, 0.71, 0.64],
            0.58,
        ),
        (
            "Solstice Pine",
            Species::Pine,
            0x5015_u32 + 389,
            [0.10, 0.22, 0.13],
            [0.28, 0.16, 0.10],
            0.54,
        ),
    ] {
        let (wood, leaves, bones) = foliage::tree(seed, species);
        // Trunk & canopy share IDENTICAL `bones` -> auto-deduplicated to 1 shared cyclic wind slice!
        let bark_rig = foliage::rig(&wood, &bones, None);
        let leaf_rig = foliage::rig(&leaves, &bones, Some(cell));
        let bark_mat = spawn_foliage_material(&mut w, &format!("{name} bark"), bark_rgb, BARK);
        let leaf_mat = spawn_foliage_material(
            &mut w,
            &format!("{name} foliage"),
            leaf_rgb,
            FOLIAGE_PROGRAM,
        );
        let wood_mesh = spawn_plant_mesh(&mut w, &format!("{name} trunk"), wood, bark_rig);
        let leaf_mesh = spawn_plant_mesh(&mut w, &format!("{name} canopy"), leaves, leaf_rig);
        tree_parts.push((name, wood_mesh, bark_mat, leaf_mesh, leaf_mat));
    }

    let (grass_mesh_data, grass_bones) = foliage::grass(0x9077);
    let grass_rig = foliage::rig(&grass_mesh_data, &grass_bones, Some(0.28));
    let grass_mat = spawn_foliage_material(
        &mut w,
        "Planter meadow grass",
        [0.16, 0.31, 0.08],
        FOLIAGE_PROGRAM,
    );
    let grass_mesh = spawn_plant_mesh(&mut w, "Courtyard grass", grass_mesh_data, grass_rig);

    // Raised limestone planters & courtyard grove framing the sunlit atrium.
    for (idx, (x, z, species_idx, yaw, scale)) in [
        (-10.8, 3.6, 0usize, 0.4, 1.05),
        (-9.6, 9.2, 1, 1.9, 0.96),
        (10.6, 3.4, 1, 2.7, 1.02),
        (9.8, 9.0, 2, 0.9, 1.08),
        (-11.4, -5.8, 2, 1.2, 1.12),
        (11.4, -5.4, 0, 2.4, 1.04),
    ]
    .into_iter()
    .enumerate()
    {
        // Raised planter curb & soil bed
        spawn_prop(
            &mut w,
            &format!("Grove planter {idx}"),
            cyl_mesh,
            marble,
            model(Vec3::new(x, 0.26, z), Vec3::new(3.2, 0.52, 3.2)),
        );
        spawn_prop(
            &mut w,
            &format!("Grove soil {idx}"),
            cyl_mesh,
            soil,
            model(Vec3::new(x, 0.49, z), Vec3::new(2.75, 0.12, 2.75)),
        );
        let (name, wood_m, bark_mat, leaf_m, leaf_mat) = tree_parts[species_idx];
        let xf = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(yaw),
            Vec3::new(x, 0.50, z),
        );
        spawn_prop(&mut w, &format!("{name} trunk {idx}"), wood_m, bark_mat, xf);
        spawn_prop(
            &mut w,
            &format!("{name} canopy {idx}"),
            leaf_m,
            leaf_mat,
            xf,
        );

        // Ring of skeletal wind-animated grass clumps around the trunk base
        for k in 0..4 {
            let a = yaw + k as f32 * (TAU * 0.25) + 0.35;
            let gx = x + a.cos() * 0.85;
            let gz = z + a.sin() * 0.85;
            let gxf = Mat4::from_scale_rotation_translation(
                Vec3::splat(1.05),
                Quat::from_rotation_y(a * 1.7),
                Vec3::new(gx, 0.52, gz),
            );
            spawn_prop(
                &mut w,
                &format!("Grass clump {idx}_{k}"),
                grass_mesh,
                grass_mat,
                gxf,
            );
        }
    }

    // --- 5. All 7 Physical Light Kinds (NVIDIA RTXDI Power Alias Table + Dual-Lobe Direct + GI) ---
    // (1) Directional soft-disk golden-hour sun (auto-synced by Procedural Sky Cubemap IBL!)
    let sun_dir = Vec3::new(-0.66, -0.36, -0.66).normalize();
    let mut sun = Light::directional([1.0, 0.74, 0.46], 2.1);
    sun.angular_radius_degrees = 1.6;
    sun.sky_fraction = 0.08;
    spawn_light(
        &mut w,
        "Solstice directional sun",
        Vec3::ZERO,
        orient_neg_z(sun_dir),
        sun,
    );

    // (2) RectArea lights: flush cool atrium skylight + 2 warm gallery wall-wash lightboxes
    spawn_light(
        &mut w,
        "Atrium skylight rect",
        Vec3::new(0., 6.32, -5.2),
        orient_neg_z(Vec3::NEG_Y),
        Light::rect_area([0.62, 0.80, 1.0], 7.5, 5.6, 3.0, 20.0),
    );
    spawn_emitter_prop(
        &mut w,
        "Atrium skylight diffuser",
        box_mesh,
        glow_skylight,
        model(Vec3::new(0., 6.46, -5.2), Vec3::new(5.6, 0.08, 3.0)),
    );
    for (side, x, dir_x) in [("West", -7.7, 1.0f32), ("East", 7.7, -1.0f32)] {
        let pos = Vec3::new(x, 3.8, -5.0);
        spawn_light(
            &mut w,
            &format!("{side} gallery lightbox"),
            pos,
            orient_neg_z(Vec3::new(dir_x, -0.25, 0.0)),
            Light::rect_area([1.0, 0.76, 0.48], 5.5, 2.4, 1.1, 14.0),
        );
        spawn_emitter_prop(
            &mut w,
            &format!("{side} lightbox panel"),
            box_mesh,
            glow_warm_box,
            model(pos - Vec3::X * dir_x * 0.08, Vec3::new(0.08, 1.1, 2.4)),
        );
    }

    // (3) DiskArea lights: 4 recessed warm-amber colonnade downlights
    for i in 0..4 {
        let x = -4.5 + i as f32 * 3.0;
        let pos = Vec3::new(x, 5.72, -3.4);
        spawn_light(
            &mut w,
            &format!("Colonnade downlight {i}"),
            pos,
            orient_neg_z(Vec3::NEG_Y),
            Light::disk_area([1.0, 0.78, 0.52], 4.8, 0.34, 12.0),
        );
        spawn_emitter_prop(
            &mut w,
            &format!("Downlight bezel {i}"),
            cyl_mesh,
            glow_warm_box,
            model(pos + Vec3::Y * 0.05, Vec3::new(0.68, 0.06, 0.68)),
        );
    }

    // (4) TubeArea lights: 2 architectural linear wall sconces flanking the gallery backdrop
    for (label, x, rgb, mat) in [
        ("Amber wall sconce", -4.2, [1.0, 0.56, 0.22], glow_tube_warm),
        ("Teal wall sconce", 4.2, [0.28, 0.82, 1.0], glow_tube_cool),
    ] {
        let pos = Vec3::new(x, 3.2, -8.55);
        spawn_light(
            &mut w,
            label,
            pos,
            Quat::IDENTITY,
            Light::tube_area(rgb, 8.5, 2.6, 0.06, 14.0),
        );
        spawn_emitter_prop(
            &mut w,
            &format!("{label} bar"),
            box_mesh,
            mat,
            model(pos, Vec3::new(2.6, 0.11, 0.11)),
        );
    }

    // (5) Spot lights: 2 soft-aperture accent beams on the astrolabe and ochre bounce alcove
    for (label, pos, target, rgb, intensity) in [
        (
            "Astrolabe accent spot",
            Vec3::new(2.4, 5.5, 2.6),
            core_center,
            [1.0, 0.92, 0.78],
            18.0,
        ),
        (
            "Terracotta alcove spot",
            Vec3::new(-3.2, 5.2, -2.6),
            Vec3::new(-7.6, 2.4, -5.2),
            [1.0, 0.72, 0.44],
            16.0,
        ),
    ] {
        let mut spot = Light::spot(rgb, intensity, 18.0, 16.0, 34.0);
        if let LightKind::Spot { radius, .. } = &mut spot.kind {
            *radius = 0.14;
        }
        spawn_light(&mut w, label, pos, orient_neg_z(target - pos), spot);
    }

    // (6) Point / Sphere lights: 6 warm hanging courtyard lanterns around the grove
    for (i, (x, y, z)) in [
        (-6.8, 2.6, 3.2),
        (6.8, 2.6, 3.2),
        (-6.2, 2.5, 7.6),
        (6.2, 2.5, 7.6),
        (-2.8, 2.4, 6.2),
        (2.8, 2.4, 6.2),
    ]
    .into_iter()
    .enumerate()
    {
        let pos = Vec3::new(x, y, z);
        spawn_light(
            &mut w,
            &format!("Courtyard lantern {i}"),
            pos,
            Quat::IDENTITY,
            Light::sphere([1.0, 0.66, 0.28], 6.5, 13.0, 0.18),
        );
        spawn_emitter_prop(
            &mut w,
            &format!("Lantern globe {i}"),
            sphere_mesh,
            glow_lantern,
            model(pos, Vec3::splat(0.32)),
        );
        spawn_prop(
            &mut w,
            &format!("Lantern post {i}"),
            cyl_mesh,
            dark_obsidian,
            model(
                Vec3::new(x, y * 0.5 - 0.08, z),
                Vec3::new(0.11, y - 0.16, 0.11),
            ),
        );
    }

    // (7) Hemisphere fill: subtle open-air sky-to-sandstone gradient
    spawn_light(
        &mut w,
        "Atrium hemisphere fill",
        Vec3::ZERO,
        Quat::IDENTITY,
        Light::hemisphere([0.36, 0.56, 0.88], [0.22, 0.16, 0.11], 0.12),
    );

    // --- 6. GPU Compute Particles: drifting golden sunlit motes around the courtyard ---
    for (label, pos) in [
        ("Atrium dust motes west", Vec3::new(-4.8, 2.2, 2.4)),
        ("Atrium dust motes east", Vec3::new(4.8, 2.2, 2.4)),
    ] {
        let mut emitter = ParticleEmitter::from_preset(ParticlePreset::Fireflies);
        emitter.shape = EmitterShape::Box {
            half_extents: [3.2, 1.8, 3.2],
        };
        emitter.emit_rate = 36.0;
        emitter.max_particles = 512;
        let mut e = Entity {
            name: label.into(),
            local: Mat4::from_translation(pos),
            ..Default::default()
        };
        e.components
            .insert(PARTICLE_EMITTER.into(), serde_json::to_value(&emitter)?);
        w.spawn(e);
    }

    // --- 7. Decoupled Core Engine Settings (ZERO legacy `lab.restir`!) ---
    let mut cfg = Entity {
        name: "Solstice Atrium settings".into(),
        ..Default::default()
    };
    cfg.components
        .insert(SETTING.into(), serde_json::to_value(Settings::default())?);
    cfg.components.insert(
        IBL_SETTING.into(),
        serde_json::to_value(ibl::Settings {
            exposure: -0.65,
            yaw: 0.0,
            sky: true,
            view: ibl::View::Combined,
            source: ibl::Source::Sky,
            hdr_path: None,
            sun_direction: None, // auto-inherits our golden-hour directional sun
            sun_color: None,
            turbidity: 3.2,
            ground_albedo: [0.20, 0.16, 0.12],
        })?,
    );
    cfg.components.insert(
        DIRECT_SETTING.into(),
        serde_json::to_value(DirectSettings {
            enabled: true,
            sampling: Sampling::Restir,
            light_source: LightSource::Scene,
            candidates: 16,
            ev: -0.35,
            ..Default::default()
        })?,
    );
    cfg.components.insert(
        GI_SETTING.into(),
        serde_json::to_value(DiffuseGiSettings {
            mode: DiffuseGi::Multi,
            gi_revision: 0,
        })?,
    );
    cfg.components.insert(
        DENOISER_SETTING.into(),
        serde_json::to_value(DenoiserSettings {
            mode: Denoise::Relax,
        })?,
    );
    cfg.components.insert(
        ACCEL_SETTING.into(),
        serde_json::to_value(AccelSettings {
            rays: RayBackend::Auto,
            mega_shadows: false,
            prefer_mega_shadows: true,
        })?,
    );
    cfg.components.insert(
        PLANT_SETTING.into(),
        serde_json::to_value(PlantSettings {
            time: 0.35,
            wind: 1.15,
            pixels: 1.35,
            mode: FoliageMode::Auto,
            prefer_mega_shadows: true,
            preset: AtmospherePreset::Meadow,
            ..Default::default()
        })?,
    );
    cfg.components.insert(POST_MODE.into(), "taa".into());
    w.spawn(cfg);

    // Prepare Cluster LOD hierarchies for all architectural & skeletal foliage meshes.
    clusters::prepare(&mut w)?;
    w.validate()?;
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{SceneExtractor, post};

    #[test]
    fn solstice_scene_validates_all_seven_light_kinds_ibl_restir_gi_and_skeletal_foliage()
    -> Result<()> {
        let world = scene()?;
        let mut kinds = [false; 7];
        for e in world.entities.values() {
            if let Some(l) = &e.light {
                match l.kind {
                    LightKind::Directional => kinds[0] = true,
                    LightKind::Point { .. } => kinds[1] = true,
                    LightKind::Spot { .. } => kinds[2] = true,
                    LightKind::RectArea { .. } => kinds[3] = true,
                    LightKind::DiskArea { .. } => kinds[4] = true,
                    LightKind::TubeArea { .. } => kinds[5] = true,
                    LightKind::Hemisphere { .. } => kinds[6] = true,
                }
            }
        }
        assert!(
            kinds.iter().all(|&k| k),
            "Solstice Atrium must include all 7 physical light kinds: {kinds:?}"
        );
        // Uses decoupled independent lighting components (no legacy lab.restir).
        assert!(world.first_raw_component("lab.restir").is_none());
        assert!(world.first_raw_component(DIRECT_SETTING).is_some());
        assert!(world.first_raw_component(GI_SETTING).is_some());
        assert!(world.first_raw_component(DENOISER_SETTING).is_some());
        assert!(world.first_raw_component(ACCEL_SETTING).is_some());
        assert!(world.first_raw_component(IBL_SETTING).is_some());
        assert!(world.first_raw_component(PLANT_SETTING).is_some());

        // Verify Nanite skeletal foliage meshes carry both cluster hierarchies and bone rigs.
        let plant_meshes = world
            .entities
            .values()
            .filter(|e| e.plant.is_some() && e.hierarchy.is_some())
            .count();
        assert!(
            plant_meshes >= 7,
            "expected >= 7 rigged plant cluster meshes (3 tree species x 2 + grass), got {plant_meshes}"
        );

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let prepared = super::super::assembly::SceneConfiguration::prepare(
            &world,
            &pool,
            crate::rhi::RayCapabilities::default(),
        )?;
        let mut extractor = SceneExtractor::from_registry(prepared.snapshot_registry.clone());
        let mut snap = extractor.snapshot(&world, camera(0.), [320, 180], prepared.materials)?;
        let mut seq = post::Sequence::default();
        let mut post_settings = post::Settings::default();
        post_settings.select(post::Mode::Taa);
        seq.assign(post_settings, &prepared.technique, &mut snap);
        let plan = prepared.technique.build(&snap)?.compile()?;
        let pass_names: Vec<&str> = plan
            .graph()
            .passes
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        for required in [
            "Vegetation wind palettes",
            "Main mesh visibility",
            "ReSTIR: initial candidate",
            "ReSTIR: trace",
            "ReSTIR: temporal resampling",
            "ReSTIR: spatial",
            "ReLAX Direct: pre-pass",
            "ReLAX Direct: temporal accumulation",
            "ReLAX Direct: history fix",
            "ReLAX Direct: À-trous step 16",
            "ReLAX Direct: history clamping",
            "GI-1.2",
            "ReLAX Indirect: pre-pass",
            "ReLAX Indirect: temporal accumulation",
            "ReLAX Indirect: history fix",
            "ReLAX Indirect: À-trous step 8",
            "ReLAX Indirect: history clamping",
            "Temporal AA resolve",
        ] {
            assert!(
                pass_names.iter().any(|n| n.starts_with(required)),
                "missing expected RDG pass prefix {required:?} in {pass_names:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4, mesh shaders, and RTX hardware"]
    fn solstice_renders_multi_light_ibl_restir_gi_and_foliage_wind_on_gpu() -> Result<()> {
        let mut engine = super::super::open(scene()?)?;
        let extent = if std::env::var_os("RENDER_LAB_SOLSTICE_SHOT").is_some() {
            [960, 540]
        } else {
            [320, 180]
        };
        let mut frames = Vec::new();
        for step in 0..16 {
            let dt = if step == 0 { 0.0 } else { 1.0 / 30.0 };
            assert!(engine.tick(dt, extent)?);
            let frame = engine
                .wait_frame(std::time::Duration::from_secs(30))
                .expect("solstice GPU frame")
                .map_err(anyhow::Error::msg)?;
            frames.push(frame);
        }
        let first = &frames[1];
        let prev = &frames[frames.len() - 2];
        let last = frames.last().unwrap();
        assert!(
            last.counters.get("Active wind bones").copied().unwrap_or(0) > 500,
            "expected shared species wind pose bank active bones > 500, got {:?}",
            last.counters
        );
        // Verify temporal convergence & non-trivial color diversity (BGRA8 readback: sky, stone, gold, foliage).
        let (mut luma_sum, mut sat_pixels, mut bright_pixels) = (0f64, 0usize, 0usize);
        for px in last.pixels.chunks_exact(4) {
            let b = f64::from(px[0]) / 255.0;
            let g = f64::from(px[1]) / 255.0;
            let r = f64::from(px[2]) / 255.0;
            let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            luma_sum += l;
            if max_c - min_c > 0.12 {
                sat_pixels += 1;
            }
            if l > 0.55 {
                bright_pixels += 1;
            }
        }
        let pixel_count = (extent[0] * extent[1]) as usize;
        let mean_luma = luma_sum / pixel_count as f64;
        assert!(
            (0.12..=0.88).contains(&mean_luma),
            "unexpected exposure mean_luma={mean_luma:.3}"
        );
        assert!(
            sat_pixels * 10 > pixel_count,
            "expected rich sky/foliage/bounce color diversity, sat_pixels={sat_pixels}/{pixel_count}"
        );
        assert!(
            bright_pixels > pixel_count / 40,
            "expected specular/sunlit highlights, bright_pixels={bright_pixels}/{pixel_count}"
        );
        // Wind + particle simulation must visibly evolve the scene across ticks.
        let changed = first
            .pixels
            .chunks_exact(4)
            .zip(last.pixels.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            changed > pixel_count / 100,
            "expected animated foliage wind + particles + temporal convergence across frames, changed={changed}"
        );
        // Verify steady-state anti-flicker temporal stability on stationary camera with 17 multi-kind lights.
        let steady_delta: f64 = prev
            .pixels
            .chunks_exact(4)
            .zip(last.pixels.chunks_exact(4))
            .map(|(a, b)| {
                let da = (f64::from(a[2]) - f64::from(b[2])).abs();
                let dg = (f64::from(a[1]) - f64::from(b[1])).abs();
                let db = (f64::from(a[0]) - f64::from(b[0])).abs();
                (da + dg + db) / 3.0
            })
            .sum::<f64>()
            / pixel_count as f64;
        assert!(
            steady_delta < 3.5,
            "excessive Solstice multi-light frame-to-frame flicker: steady_delta={steady_delta:.3}/255"
        );
        if let Ok(path) = std::env::var("RENDER_LAB_SOLSTICE_SHOT") {
            crate::recording::save_capture(path, extent, last.pixels.clone())?;
        }
        Ok(())
    }
}
