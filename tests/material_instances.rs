use anyhow::Result;
use glam::{Mat4, Vec3};
use render_lab::{
    render::{Camera, Forward, MaterialId, SceneExtractor, Snapshot, Technique},
    scene::{
        Appearance, Entity, Id, Ink, Instance, Material, MaterialInstance, MaterialParameters,
        Mesh, Skin, World,
    },
};
use std::sync::Arc;

fn actors() -> (World, Id, Id, [Id; 2], [Id; 2]) {
    let mut w = World::default();
    let definition = w.spawn(Entity {
        material: Some(Box::new(Material {
            base_color: [1.; 4],
            ..Default::default()
        })),
        ..Default::default()
    });
    let uniform = w.spawn(Entity {
        material_instance: Some(Box::new(MaterialInstance {
            definition,
            parameters: MaterialParameters {
                roughness: Some(0.3),
                ..Default::default()
            },
        })),
        ..Default::default()
    });
    let mesh = w.spawn(Entity {
        mesh: Some(Arc::new(Mesh {
            positions: vec![[-0.5, -0.6, 0.], [0.5, -0.6, 0.], [0., 0.65, 0.]],
            indices: vec![0, 1, 2],
            normals: vec![[0., 0., 1.]; 3],
            uv: vec![],
            weights: vec![[1., 0., 0., 0.]; 3],
            joints: vec![[0; 4]; 3],
        })),
        ..Default::default()
    });
    let mut joints = [0; 2];
    let ids = std::array::from_fn(|n| {
        let pos = Mat4::from_translation(Vec3::new(if n == 0 { -0.75 } else { 0.75 }, 0., 0.));
        let joint = w.spawn(Entity {
            local: pos,
            ..Default::default()
        });
        joints[n] = joint;
        let skin = w.spawn(Entity {
            skin: Some(Box::new(Skin {
                joints: vec![joint],
                inverse_bind: vec![Mat4::IDENTITY],
            })),
            ..Default::default()
        });
        let mut i = Instance::new(mesh, Some(uniform));
        i.appearance.tint = if n == 0 { [255, 0, 0] } else { [0, 255, 0] };
        w.spawn(Entity {
            instance: Some(i),
            skin_binding: Some(skin),
            ..Default::default()
        })
    });
    (w, definition, uniform, ids, joints)
}

#[test]
fn material_dependencies_and_actor_edits_preserve_frozen_snapshots() -> Result<()> {
    let (mut w, def, uniform, [left, right], joints) = actors();
    let parameters = |value| MaterialParameters {
        roughness: Some(0.3),
        diffuse_transmission: Some(value),
        ..Default::default()
    };
    assert!(w.set_material_parameters(uniform, parameters(1.1)).is_err());
    w.set_material_parameters(uniform, parameters(0.35))?;
    w.validate()?;
    let mut x = SceneExtractor::default();
    let mut extract = |w: &World| x.snapshot(w, Camera::default(), [128, 80], Default::default());
    let before = extract(&w)?;
    let mut defaults = (**w.entities[&def].material.as_ref().unwrap()).clone();
    assert_eq!(defaults.surface.diffuse_transmission, 0.);
    defaults.metallic = 0.8;
    defaults.surface.diffuse_transmission = 0.15;
    w.set_material(def, defaults)?;
    let next = extract(&w)?;
    assert!(!next.scene.stats.full_rebuild);
    assert_eq!(next.scene.materials()[&MaterialId(uniform)].metallic, 0.8);
    assert_eq!(next.scene.materials()[&MaterialId(uniform)].roughness, 0.3);
    assert_eq!(
        next.scene.materials()[&MaterialId(uniform)]
            .surface
            .diffuse_transmission,
        0.35
    );
    assert_eq!(before.scene.materials()[&MaterialId(uniform)].metallic, 0.);
    w.set_appearance(
        left,
        Appearance {
            tint: [0, 0, 255],
            ink: Ink::Off,
            style: None,
        },
    )?;
    w.set_local(joints[0], Mat4::from_translation(Vec3::Y))?;
    let after = extract(&w)?;
    assert!(!after.scene.stats.full_rebuild);
    let find = |s: &Snapshot, id| {
        s.scene
            .instances()
            .iter()
            .find(|i| i.id == id)
            .unwrap()
            .clone()
    };
    assert_eq!(find(&after, left).appearance.tint, [0, 0, 255]);
    assert_eq!(find(&before, left).appearance.tint, [255, 0, 0]);
    assert_eq!(find(&after, right).appearance.tint, [0, 255, 0]);
    assert_eq!(find(&after, left).material, find(&after, right).material);
    assert_eq!(find(&after, right).palette, find(&before, right).palette);
    assert_ne!(find(&after, left).palette, find(&before, left).palette);
    let temp = tempfile::tempdir()?;
    let file = temp.path().join("actors.json");
    w.save(&file)?;
    assert_eq!(
        find(&extract(&World::load(&file)?)?, left).appearance.ink,
        Ink::Off
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heap"]
fn two_views_select_independent_skinned_actors() -> Result<()> {
    let (mut world, _, _, [left, right], _) = actors();
    let camera = Camera {
        target: Vec3::ZERO,
        distance: 3.8,
        yaw: 0.,
        pitch: 0.,
        ..Default::default()
    };
    let mut view = Snapshot::new(&world, camera, [160, 96], Default::default())?;
    let technique = Forward::default();
    let mut gpu = render_lab::rhi::Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut render = |s: &Snapshot| -> Result<Vec<u8>> {
        Ok(gpu.execute(technique.build(s)?.compile()?, &pool)?.pixels)
    };
    let base = render(&view)?;
    let mut colors = std::collections::BTreeMap::new();
    for px in base.chunks_exact(4) {
        *colors.entry(<[u8; 4]>::try_from(px)?).or_insert(0usize) += 1;
    }
    let mut common = colors
        .iter()
        .map(|(pixel, &count)| (count, pixel))
        .collect::<Vec<_>>();
    common.sort_unstable_by(|a, b| b.cmp(a));
    let dominant = |channel: usize| {
        base.chunks_exact(4)
            .filter(|c| {
                c[channel] > 60
                    && (0..3)
                        .filter(|&i| i != channel)
                        .all(|other| u16::from(c[channel]) > 2 * u16::from(c[other]))
            })
            .count()
    };
    assert!(
        dominant(2) > 20 && dominant(1) > 20,
        "expected red and green actors, most frequent BGRA pixels {:?}",
        &common[..common.len().min(8)]
    );
    let mut other = view.for_camera(camera, [160, 96]);
    view.selected = Some(left);
    other.selected = Some(right);
    let a = render(&view)?;
    let b = render(&other)?;
    let changes = |a: &[u8]| {
        base.chunks_exact(4)
            .zip(a.chunks_exact(4))
            .enumerate()
            .filter_map(|(i, (p, q))| (p != q).then_some(i))
            .collect::<std::collections::BTreeSet<_>>()
    };
    let sa = changes(&a);
    let sb = changes(&b);
    assert!(sa.len() > 5 && sb.len() > 5 && sa.is_disjoint(&sb));
    world.entities.remove(&left);
    let mut unloaded = Snapshot::new(&world, camera, [160, 96], Default::default())?;
    let empty = render(&unloaded)?;
    unloaded.selected = Some(left);
    assert_eq!(empty, render(&unloaded)?);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heap"]
fn emissive_map_uses_the_authored_uv_for_solid_masked_and_blended_surfaces() -> Result<()> {
    use render_lab::scene::{AlphaMode, SurfaceVertices, Texture};
    let (mut world, definition, _, [left, right], _) = actors();
    world.entities.remove(&right);
    let tex = world.spawn(Entity {
        texture: Some(Arc::new(Texture {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 255, 0, 255],
        })),
        ..Default::default()
    });
    let mesh = world.entities[&left].instance.as_ref().unwrap().mesh;
    let row = world.entities.get_mut(&mesh).unwrap();
    Arc::make_mut(row.mesh.as_mut().unwrap()).uv = vec![[0.25, 0.5]; 3];
    row.surface_vertices = Some(Arc::new(SurfaceVertices {
        secondary_uv: vec![[0.75, 0.5]; 3],
        tangents: vec![],
    }));
    let mut mat = (**world.entities[&definition].material.as_ref().unwrap()).clone();
    mat.base_color = [0., 0., 0., 1.];
    mat.surface.emissive = Some(tex);
    mat.surface.emission = [1.; 3];
    mat.gi_hit.two_sided = true;
    let camera = Camera {
        distance: 3.8,
        yaw: 0.,
        pitch: 0.,
        ..Default::default()
    };
    let technique = Forward::default();
    let mut gpu = render_lab::rhi::Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    for alpha in [
        AlphaMode::Opaque,
        AlphaMode::Mask { cutoff: 0.5 },
        AlphaMode::Blend,
    ] {
        mat.alpha_mode = alpha;
        for (secondary, channel) in [(true, 1usize), (false, 2)] {
            mat.surface.secondary_emissive = secondary;
            world.set_material(definition, mat.clone())?;
            let view = Snapshot::new(&world, camera, [160, 96], Default::default())?;
            let pixels = gpu
                .execute(technique.build(&view)?.compile()?, &pool)?
                .pixels;
            assert!(
                pixels
                    .chunks_exact(4)
                    .filter(|c| c[channel] > 190 && c[3 - channel] < 90)
                    .count()
                    > 20,
                "emissive channel {channel} was absent for {alpha:?}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heap"]
fn virtual_texture_refines_across_tiles_with_independent_physical_pages() -> Result<()> {
    use render_lab::scene::TexturePages;

    // Two red texels straddle a tile boundary beyond the first 64 KiB page.
    // The coarse mip is green, so both the initial fallback and the later fetch are observable.
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("seam.pages");
    let image = image::RgbaImage::from_fn(513, 257, |x, y| {
        image::Rgba(if (255..=256).contains(&x) && y == 195 {
            [255, 0, 0, 255]
        } else {
            [0, 255, 0, 255]
        })
    });
    TexturePages::cook(&path, image)?;
    let (tail, details) = TexturePages::open(&path)?;
    let (mut world, definition, _, [left, right], _) = actors();
    world.entities.remove(&right);
    let texture = world.spawn(Entity {
        texture: Some(Arc::new(tail)),
        texture_pages: details.map(Arc::new),
        ..Default::default()
    });
    world
        .entities
        .get_mut(&definition)
        .unwrap()
        .material
        .as_mut()
        .unwrap()
        .texture = Some(texture);
    let actor = world
        .entities
        .get_mut(&left)
        .unwrap()
        .instance
        .as_mut()
        .unwrap();
    actor.appearance.tint = [255; 3];
    let mesh = actor.mesh;
    Arc::make_mut(
        world
            .entities
            .get_mut(&mesh)
            .unwrap()
            .mesh
            .as_mut()
            .unwrap(),
    )
    .uv = vec![[256.0 / 513.0, 195.5 / 257.0]; 3];
    let camera = Camera {
        distance: 3.8,
        yaw: 0.,
        pitch: 0.,
        ..Default::default()
    };
    let mut gpu = render_lab::rhi::Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let view = Snapshot::new(&world, camera, [160, 96], Default::default())?;
    let pipeline = Forward::default();
    let run =
        |gpu: &mut render_lab::rhi::Backend| gpu.execute(pipeline.build(&view)?.compile()?, &pool);
    // Frame pixels are BGRA. Comparing channels also tolerates the neutral specular contribution.
    let dominant = |image: &[u8], channel: usize, other: usize| {
        image
            .chunks_exact(4)
            .filter(|c| c[channel] > 60 && u16::from(c[channel]) > 2 * u16::from(c[other]))
            .count()
    };
    let first = run(&mut gpu)?;
    assert!(first.counters["VT fallback samples"] > 0 && dominant(&first.pixels, 1, 2) > 20);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let fine = run(&mut gpu)?;
        if fine.counters["VT fallback samples"] == 0 && dominant(&fine.pixels, 2, 1) > 20 {
            return Ok(());
        }
        anyhow::ensure!(
            std::time::Instant::now() < deadline,
            "detail failed to refine across the tile boundary"
        );
    }
}
