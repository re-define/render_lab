//! Exercise shared material texture packing, incremental extraction, and Vulkan paged uploads.
use super::*;
use crate::{
    render::{Camera, Forward, MaterialPrograms, SceneExtractor, Snapshot, Technique},
    rhi::Backend,
    scene::{Entity, Instance, Light, Material, Mesh, Shading, Texture, World},
};
use glam::{Mat4, Vec3};

fn solid(width: u32, height: u32, color: [u8; 4]) -> Arc<Texture> {
    Arc::new(Texture {
        width,
        height,
        rgba: color.repeat((width * height) as usize),
    })
}

fn spawn_textured_material(world: &mut World, name: &str, texture: Arc<Texture>) -> (Id, Id) {
    let tex_id = world.spawn(Entity {
        name: format!("{name} texture"),
        texture: Some(texture),
        ..Default::default()
    });
    let mat_id = world.spawn(Entity {
        name: format!("{name} material"),
        material: Some(Box::new(Material {
            base_color: [1., 1., 1., 1.],
            roughness: 0.65,
            metallic: 0.0,
            shading: Shading::Pbr,
            texture: Some(tex_id),
            ..Default::default()
        })),
        ..Default::default()
    });
    (tex_id, mat_id)
}

fn hit_region(view: &Snapshot, material: Id) -> Result<(u64, [u32; 3])> {
    let mut graph = FrameGraph::new([1, 1]);
    let (resource, revision) = Atlas::gi_hit_table(&view.scene, &mut graph)?;
    let header =
        super::gi::HEADER_ROWS * 4 * view.scene.routes.material_slots[&MaterialId(material)] + 8;
    let rows = graph.table_rows(resource).unwrap();
    Ok((
        revision,
        std::array::from_fn(|i| u32::from_ne_bytes(rows.record(header + i).try_into().unwrap())),
    ))
}

#[test]
#[ignore = "requires Vulkan 1.4 mesh shaders and descriptor heaps"]
fn texture_replacement_preserves_other_texels_and_grows_within_slack_before_reallocating()
-> Result<()> {
    let mut world = World::default();
    let quad = world.spawn(Entity {
        name: "Quad".into(),
        mesh: Some(Arc::new(Mesh {
            positions: vec![
                [-0.8, -0.8, 0.],
                [0.8, -0.8, 0.],
                [0.8, 0.8, 0.],
                [-0.8, 0.8, 0.],
            ],
            normals: vec![[0., 0., 1.]; 4],
            uv: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
            indices: vec![0, 1, 2, 0, 2, 3],
            joints: vec![],
            weights: vec![],
        })),
        ..Default::default()
    });
    let white = solid(64, 64, [255, 255, 255, 255]);
    let red = solid(64, 64, [230, 25, 40, 255]);
    let large = solid(128, 64, [230, 25, 40, 255]);

    let (ground, ground_mat) =
        spawn_textured_material(&mut world, "Ground", solid(128, 128, [90, 120, 80, 255]));
    let (bark, bark_mat) = spawn_textured_material(&mut world, "Bark", white.clone());
    let (untouched, untouched_mat) =
        spawn_textured_material(&mut world, "Trim", solid(16, 8, [200, 180, 150, 255]));

    world.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::splat(2.5),
            glam::Quat::IDENTITY,
            Vec3::new(0., 0., -0.5),
        ),
        instance: Some(Instance::new(quad, Some(ground_mat))),
        ..Default::default()
    });
    for x in [-0.45, 0.45] {
        world.spawn(Entity {
            local: Mat4::from_scale_rotation_translation(
                Vec3::splat(0.55),
                glam::Quat::IDENTITY,
                Vec3::new(x, 0., 0.1),
            ),
            instance: Some(Instance::new(quad, Some(bark_mat))),
            ..Default::default()
        });
    }
    world.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::splat(0.25),
            glam::Quat::IDENTITY,
            Vec3::new(0., 0.95, 0.05),
        ),
        instance: Some(Instance::new(quad, Some(untouched_mat))),
        ..Default::default()
    });
    world.spawn(Entity {
        local: Mat4::from_rotation_x(-0.55),
        light: Some(Box::new(Light::directional([1., 1., 1.], 3.2))),
        ..Default::default()
    });

    let camera = Camera {
        target: Vec3::ZERO,
        distance: 2.8,
        yaw: 0.,
        pitch: 0.,
        near_floor: 0.,
    };
    let config = Arc::new(MaterialPrograms::default());
    let mut extractor = SceneExtractor::default();
    let snapshot = |extractor: &mut SceneExtractor, world: &World| {
        extractor.snapshot(world, camera, [192, 128], config.clone())
    };

    let cold = snapshot(&mut extractor, &world)?;
    let cold_atlas = Atlas::cached(&cold.scene)?;
    let cold_layout = cold_atlas.locations.clone();
    let (original_gi, region) = hit_region(&cold, bark_mat)?;
    assert_eq!(region, cold_layout[&bark]);
    let bytes = cold_atlas.pixels.bytes();
    let old_word = cold_atlas
        .pixels
        .record(cold_layout[&bark][0] as usize)
        .to_vec();

    for i in 0..4 {
        let rebuilt =
            AtlasCache::default().get(&cold.scene, &BTreeMap::new(), "Base color texels")?;
        assert_eq!(rebuilt.locations, cold_layout);
        let texture = if i % 2 == 0 { &red } else { &white };
        world.set_texture(bark, texture.clone())?;
        let changed = snapshot(&mut extractor, &world)?;
        assert!(!changed.scene.stats.full_rebuild);
        assert_eq!(changed.scene.stats.entities_visited, 1);
        assert_eq!(changed.scene.stats.instances_updated, 0);
        let a = Atlas::cached(&changed.scene)?;
        let cached = Atlas::cached(&changed.scene)?;
        assert!(Arc::ptr_eq(&cached, &a));
        assert_eq!(a.locations, cold_layout);
        assert_eq!(
            a.pixels.record(a.locations[&bark][0] as usize),
            &texture.rgba[..4]
        );
    }
    assert_eq!(
        cold_atlas.pixels.record(cold_layout[&bark][0] as usize),
        old_word
    );

    let gpu = &mut Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let tech = Forward::default();
    let mut render = |mut view: Snapshot| -> Result<_> {
        view.buffer_atomic64 = gpu.buffer_atomic64();
        view.ray_caps = gpu.ray_capabilities();
        gpu.execute(tech.build(&view)?.compile()?, &pool)
    };
    let first = render(snapshot(&mut extractor, &world)?)?;
    let hot = render(snapshot(&mut extractor, &world)?)?;
    assert_eq!(first.profile.atlas_upload_bytes, bytes as u64);
    assert_eq!(hot.profile.atlas_upload_bytes, 0);

    world.set_texture(bark, red.clone())?;
    let edited_view = snapshot(&mut extractor, &world)?;
    let (edited_gi, region) = hit_region(&edited_view, bark_mat)?;
    assert_ne!(edited_gi, original_gi);
    assert_eq!(region, cold_layout[&bark]);
    let edited = render(edited_view)?;
    assert_eq!(edited.profile.atlas_upload_bytes, red.rgba.len() as u64);

    let color_delta = |a: &[u8], b: &[u8]| {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| a.iter().zip(*b).take(3).any(|(&a, &b)| a.abs_diff(b) > 8))
            .count()
    };
    let noise = color_delta(&first.pixels, &hot.pixels);
    let changed = color_delta(&hot.pixels, &edited.pixels);
    assert!(
        changed > noise + 64,
        "visible quad pixels changed {changed}, same-pose baseline {noise}"
    );

    world.set_texture(bark, large)?;
    let grown = snapshot(&mut extractor, &world)?;
    let new = Atlas::cached(&grown.scene)?;
    assert_eq!(new.locations[&ground], cold_layout[&ground]);
    assert_eq!(new.locations[&untouched], cold_layout[&untouched]);
    assert_ne!(new.locations[&bark][0], cold_layout[&bark][0]);
    assert_eq!(&new.locations[&bark][1..], &[128, 64]);
    let (larger_gi, region) = hit_region(&grown, bark_mat)?;
    assert_ne!(larger_gi, edited_gi);
    assert_eq!(region, new.locations[&bark]);
    for id in [ground, untouched] {
        let base = new.locations[&id][0] as usize;
        let words = grown.scene.textures[&id].rgba.len() / 4;
        for offset in (0..words).step_by(1024).chain([words - 1]) {
            assert_eq!(
                new.pixels.record(base + offset),
                cold_atlas.pixels.record(base + offset)
            );
        }
    }
    let resized = render(grown)?;
    assert_eq!(resized.profile.atlas_upload_bytes, 128 * 64 * 4);
    assert_eq!(
        first.memory.atlas.as_ref().unwrap().allocated_bytes,
        resized.memory.atlas.as_ref().unwrap().allocated_bytes
    );

    world.set_texture(bark, solid(256, 128, [230, 25, 40, 255]))?;
    let beyond = snapshot(&mut extractor, &world)?;
    let beyond_bytes = Atlas::cached(&beyond.scene)?.pixels.bytes() as u64;
    let expanded = render(beyond)?;
    assert_eq!(expanded.profile.atlas_upload_bytes, beyond_bytes);
    assert!(
        expanded.memory.atlas.as_ref().unwrap().allocated_bytes
            > resized.memory.atlas.as_ref().unwrap().allocated_bytes
    );

    world.set_texture(bark, white)?;
    let restored = render(snapshot(&mut extractor, &world)?)?;
    let restored_delta = color_delta(&hot.pixels, &restored.pixels);
    assert!(
        restored_delta <= noise,
        "restoring the texture changed {restored_delta} pixels; baseline {noise}"
    );
    Ok(())
}
