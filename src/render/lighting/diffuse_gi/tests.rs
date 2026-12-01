use super::*;
use crate::assets::primitives::cube;
use crate::{
    render::{Camera, MaterialPrograms, RaySurface, SurfaceBuffers},
    rhi::Backend,
    scene::{
        Entity, GiHitMaterial, GiHitModel, GiTexture, Id, Instance, Material, Mesh, Texture, World,
    },
};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

fn mesh(world: &mut World, name: &str, data: Mesh) -> Id {
    world.spawn(Entity {
        name: name.into(),
        mesh: Some(Arc::new(data)),
        ..Default::default()
    })
}

fn object(
    world: &mut World,
    mesh_id: Id,
    mat_id: Id,
    name: &str,
    pos: [f32; 3],
    scale: [f32; 3],
) -> Id {
    world.spawn(Entity {
        name: name.into(),
        local: Mat4::from_scale_rotation_translation(scale.into(), Quat::IDENTITY, Vec3::from(pos)),
        instance: Some(Instance::new(mesh_id, Some(mat_id))),
        ..Default::default()
    })
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn barycentric_texture_sampling_and_delayed_second_bounce() -> Result<()> {
    check_bounces(false, false)
}

#[test]
#[ignore = "requires VK_KHR_ray_tracing_pipeline and VK_KHR_acceleration_structure"]
fn hardware_hits_sample_barycentric_textures_and_transfer_delayed_light() -> Result<()> {
    check_bounces(true, false)
}

#[test]
#[ignore = "requires VK_KHR_ray_query"]
fn inline_queries_preserve_hit_uv_and_second_bounce() -> Result<()> {
    check_bounces(true, true)
}
fn check_bounces(hardware: bool, inline: bool) -> Result<()> {
    let mut world = World::default();
    let texels = [128, 0, 0, 255, 0, 255, 0, 255];
    let texture = world.spawn(Entity {
        texture: Some(Arc::new(Texture {
            width: 2,
            height: 1,
            rgba: texels.to_vec(),
        })),
        ..Default::default()
    });
    let map_pixels = [0, 0, 0, 255, 0, 255, 255, 255];
    let map = world.spawn(Entity {
        texture: Some(Arc::new(Texture {
            width: 2,
            height: 1,
            rgba: map_pixels.to_vec(),
        })),
        ..Default::default()
    });
    let geometry = mesh(&mut world, "Test geometry", cube());
    let mut material = |name: &str, gi_hit| {
        let mat = world.spawn(Entity {
            name: name.into(),
            material: Some(Material {
                base_color: [1.; 4],
                gi_hit,
                ..Default::default()
            }),
            ..Default::default()
        });
        object(&mut world, geometry, mat, name, [0.; 3], [1.; 3]);
        mat
    };
    let emitter = material(
        "Painted emitter",
        GiHitMaterial {
            model: GiHitModel::Unlit,
            texture: GiTexture::Texture(texture),
            ..Default::default()
        },
    );
    use crate::scene::GiNode;
    let painted = material(
        "Channel program",
        GiHitMaterial {
            model: GiHitModel::Program {
                nodes: vec![
                    GiNode::Texture(GiTexture::Texture(texture)),
                    GiNode::Luminance(0),
                    GiNode::Constant([0., 0., 2.]),
                    GiNode::Multiply([1, 2]),
                    GiNode::Constant([0.; 3]),
                ],
                diffuse: 4,
                emission: 3,
            },
            ..Default::default()
        },
    );
    let reflector = material("Diffuse", GiHitMaterial::default());
    let cel = material("Cel reflector", GiHitMaterial::default());
    let mapped = material("Mapped metal", GiHitMaterial::default());
    let metallic = material("Metal reflector", GiHitMaterial::default());
    world
        .entities
        .get_mut(&cel)
        .unwrap()
        .material
        .as_mut()
        .unwrap()
        .shading = crate::scene::Shading::Toon;
    world
        .entities
        .get_mut(&metallic)
        .unwrap()
        .material
        .as_mut()
        .unwrap()
        .metallic = 1.;
    let m = world
        .entities
        .get_mut(&mapped)
        .unwrap()
        .material
        .as_mut()
        .unwrap();
    m.metallic = 1.;
    m.pbr_map = Some(crate::scene::PbrMap::MetallicRoughness(map));
    world
        .entities
        .get_mut(&emitter)
        .unwrap()
        .material
        .as_mut()
        .unwrap()
        .metallic = 1.;
    world.validate()?;
    let view = Snapshot::new(
        &world,
        Camera::default(),
        [8, 8],
        Arc::new(MaterialPrograms::default()),
    )?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut backend = Backend::open()?;
    let mut draw =
        |first, vertex_u: f32, mode: DiffuseGi, tick: u32, sequence: u64| -> Result<[f32; 3]> {
            // One primary surface between two facing planes. There are no analytic lights.
            // At the central hit the barycentrics are (1/4,1/4,1/2).
            let mut g = FrameGraph::new(view.extent);
            let mut geometry = Vec::new();
            for (z, m, normal) in [(0.012, first, -1.), (-0.012, emitter, 1.)] {
                // Keep the returning green emitter fixed while scanning the first-hit material UV.
                let u = if m == emitter && first != emitter {
                    1.5
                } else {
                    vertex_u
                };
                let mut triangle = [[0f32; 4]; 8];
                triangle[..3].copy_from_slice(&[
                    [-16., -16., z, 0.],
                    [16., -16., z, 0.],
                    [0., 16., z, u],
                ]);
                triangle[3..6].fill([0., 0., normal, 0.5]);
                let slot = view.scene.routes.material_slots[&crate::render::MaterialId(m)] as u32;
                triangle[7][0] = f32::from_bits(slot);
                if hardware {
                    // Give the two local triangles instance transforms. Exercise both
                    // per-face material IDs (foliage) and per-instance IDs (rigid meshes).
                    let model = glam::Mat4::from_scale_rotation_translation(
                        glam::Vec3::new(2., 0.5, 1.),
                        glam::Quat::IDENTITY,
                        glam::Vec3::Z * z,
                    );
                    let mut vertices = Vec::new();
                    for j in 0..3 {
                        let [x, y, _, u] = triangle[j];
                        vertices.extend([[x * 0.5, y * 2., 0., u], triangle[3 + j]]);
                    }
                    let vertices = g.input(
                        "Local plane vertices",
                        bytemuck::cast_slice(&vertices).to_vec(),
                    );
                    let faces = g.input(
                        "Plane face",
                        bytemuck::cast_slice(&[0u32, 1, 2, slot]).to_vec(),
                    );
                    g.products.ray_surfaces.push(RaySurface::new(
                        SurfaceBuffers {
                            vertices,
                            faces,
                            count: 1,
                            model,
                        },
                        [1.; 4],
                        0.,
                        false,
                        if normal < 0. { u32::MAX } else { slot },
                    ));
                }
                geometry.extend_from_slice(&triangle);
            }
            let mut atlas = vec![255u8; 4];
            atlas.extend(texels);
            atlas.extend(map_pixels);
            g.products.material_atlas = Some(g.input("Test texels", atlas));
            let s = [0f32, 0., 0., 1., 0., 0., 1., f32::from_bits(1)];
            let surface = g.input(
                "Visible plane",
                bytemuck::cast_slice(&s.repeat(64)).to_vec(),
            );
            let mut controls = [0u32; 36];
            controls[8] = 8;
            controls[9] = 8;
            controls[15] = (mode as u32 as f32).to_bits();
            let config = g.input("Controls", bytemuck::cast_slice(&controls).to_vec());
            let surface_hits = g.input("No screen hits", vec![0xff; 64 * 8]);
            let lights = g.input("No lights", vec![0; 16]);
            let history = g.input("Clock", bytemuck::cast_slice(&[tick, 0, 0, 0]).to_vec());
            let scene = if hardware {
                RayScene::build(
                    &mut g,
                    if inline {
                        rays::Traversal::Inline
                    } else {
                        rays::Traversal::Pipeline
                    },
                    true,
                    None,
                )?
            } else {
                let bounds = [-16f32, -16., -0.013, 0., 16., 16., 0.013, f32::from_bits(2)];
                RayScene::Software {
                    nodes: g.input("One leaf", bytemuck::cast_slice(&bounds).to_vec()),
                    triangles: g.input("Planes", bytemuck::cast_slice(&geometry).to_vec()),
                    deformed: rays::software(&mut g, true)?,
                }
            };
            let old_pixels = g.input("No reprojection", vec![255; 16]);
            let output = build(
                &mut g,
                &view,
                mode,
                sequence,
                Inputs {
                    scene: &scene,
                    raster: [surface; 3],
                    surface,
                    surface_hits,
                    config,
                    lights,
                    history,
                    old_pixels,
                },
            )?;
            g.set_output(output);
            let frame = backend.execute(g.compile()?, &pool)?;
            Ok(std::array::from_fn(|i| {
                f32::from_ne_bytes(frame.pixels[i * 4..i * 4 + 4].try_into().unwrap())
            }))
        };
    let red = draw(emitter, 0.5, DiffuseGi::Single, 1, 1)?;
    let green = draw(emitter, 1.5, DiffuseGi::Single, 1, 2)?;
    assert!((red[0] - 0.216).abs() < 0.015 && red[1] < 0.012, "{red:?}");
    assert!(green[1] > 0.98 && green[0] < 0.012, "{green:?}");
    assert_eq!(draw(reflector, 1.5, DiffuseGi::Single, 1, 3)?, [0.; 3]);
    assert_eq!(draw(reflector, 1.5, DiffuseGi::Multi, 1, 4)?, [0.; 3]);
    let mut bounced = 0f32;
    for tick in 2..=8 {
        bounced = bounced.max(draw(reflector, 1.5, DiffuseGi::Multi, tick, 4)?[1]);
    }
    assert!(bounced > 0.4, "delayed emitter energy {bounced}");
    let mut response = |id, u, seq| -> Result<f32> {
        let mut peak = 0f32;
        for tick in 1..=8 {
            peak = peak.max(draw(id, u, DiffuseGi::Multi, tick, seq)?[1]);
        }
        Ok(peak)
    };
    let toon = response(cel, 1.5, 9)?;
    assert!(
        (toon - bounced).abs() < 0.002,
        "visible shader changed GI: PBR {bounced}, cel {toon}"
    );
    assert_eq!(response(metallic, 1.5, 10)?, 0.);
    let dielectric = response(mapped, 0.5, 11)?;
    let metal = response(mapped, 1.5, 12)?;
    assert!(
        dielectric > 0.35 && metal < 0.035,
        "UV-mapped PBR response {dielectric}, {metal}"
    );
    eprintln!(
        "diffuse probe peaks: PBR={bounced:.6} Toon={toon:.6} dielectric_texel={dielectric:.6} metal_texel={metal:.6}"
    );
    let uncached = draw(emitter, 1.5, DiffuseGi::Uncached, 1, 5)?;
    assert!(uncached[1] > 0.98 && uncached[0] < 0.012, "{uncached:?}");
    assert_eq!(draw(reflector, 1.5, DiffuseGi::Uncached, 2, 5)?, [0.; 3]);
    let blue = draw(painted, 1.5, DiffuseGi::Single, 1, 5)?;
    assert!(
        blue[0] < 0.001 && blue[1] < 0.001 && (blue[2] - 1.4304).abs() < 0.035,
        "{blue:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn mixed_scene_switches_estimators_and_filters_on_the_same_direct_input() -> Result<()> {
    use crate::experiments::restir;
    use crate::render::{SceneExtractor, ibl, lighting::LightStack, post};
    use crate::scene::Shading;
    let mut world = restir::scene::scene()?;
    for entity in world.entities.values_mut() {
        if let Some(material) = &mut entity.material
            && matches!(entity.name.as_str(), "Blue ceramic" | "Iron oxide")
        {
            material.shading = Shading::Toon;
        }
    }
    world.spawn(Entity {
        name: "Environment light settings".into(),
        components: [(
            ibl::SETTING.into(),
            serde_json::json!({
                "exposure": -4., "yaw": 0., "sky": false, "view": "combined",
            }),
        )]
        .into(),
        ..Default::default()
    });
    world.validate()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let mut gpu = Backend::open()?;
    let mut materials = MaterialPrograms::default();
    static TEST_LIGHTS: &[crate::render::lighting::Registration] =
        &[restir::REGISTRATION, ibl::REGISTRATION];
    let (technique, camera) =
        LightStack::open_with(&world, &mut materials, &pool, TEST_LIGHTS)?.unwrap();
    let materials = Arc::new(materials);
    let mut extract = SceneExtractor::default();
    let mut sequence = post::Sequence::default();
    let (id, value) = world.first_raw_component(restir::SETTING).unwrap();
    let mut config = value.clone();
    config["sampling"] = "reference".into();
    config["lights"] = 32.into();
    config["reference_samples"] = 32.into();
    config["rays"] = "software".into();
    let mut images = Vec::new();
    for (gi, denoise) in [
        ("direct", "off"),
        ("single", "off"),
        ("uncached", "off"),
        ("uncached", "spatial"),
        ("direct", "off"),
    ] {
        config["gi"] = gi.into();
        config["denoise"] = denoise.into();
        world.set_setting(id, restir::SETTING, config.clone());
        for step in 0..6 {
            let mut view = extract.snapshot(&world, camera, [320, 180], materials.clone())?;
            sequence.assign(Default::default(), &technique, &mut view);
            let graph = technique.build(&view)?;
            let has = |name| graph.passes.iter().any(|p| p.name == name);
            assert!(has("Stratified direct-light reference"));
            assert_eq!(
                has("Uncached GI: average first-hit radiance"),
                gi == "uncached"
            );
            assert_eq!(has("À-trous denoise step 1"), denoise == "spatial");
            assert_eq!(
                graph
                    .resources
                    .iter()
                    .any(|(name, _)| name == "GI-1.2 world radiance cells"),
                gi == "single"
            );
            assert!(
                graph
                    .resources
                    .iter()
                    .any(|(name, _)| name.contains("environment") || name.contains("IBL")),
                "missing environment provider"
            );
            let frame = gpu.execute(graph.compile()?, &pool)?;
            if step == 5 {
                images.push(frame.pixels);
            }
        }
    }
    let changed = |a: usize, b: usize| {
        images[a]
            .chunks_exact(4)
            .zip(images[b].chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    };
    assert_eq!(
        changed(0, 4),
        0,
        "restoring direct-only must restore the fixed reference image"
    );
    for (a, b) in [(0, 1), (0, 2), (1, 2), (2, 3)] {
        assert!(changed(a, b) > 32, "switch {a}->{b} changed too few pixels");
    }
    Ok(())
}
