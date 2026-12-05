use anyhow::Result;
use glam::{Mat4, Vec3};
use render_lab::{
    import,
    render::{
        Camera, Forward, GeometryPath, MaterialId, MeshId, RenderScene, SceneExtractor, Snapshot,
        Technique,
    },
    scene::*,
};
use serde_json::json;
use std::{fs, path::Path, sync::Arc};

fn extract(extractor: &mut SceneExtractor, world: &World) -> Result<Snapshot> {
    extractor.snapshot(world, Camera::default(), [128, 80], Default::default())
}

#[test]
fn sparse_edits_coalesce_preserve_in_flight_snapshots_and_reconcile_lagging_readers() -> Result<()>
{
    let mut world = World::demo();
    let instance = world
        .entities
        .iter()
        .find(|(_, e)| e.instance.is_some())
        .unwrap();
    let id = *instance.0;
    let material = instance.1.instance.as_ref().unwrap().material.unwrap();
    let another = world.spawn(Entity {
        instance: world.entities[&id].instance.clone(),
        ..Default::default()
    });
    let mut fast = SceneExtractor::default();
    let mut slow = SceneExtractor::default();
    let first = extract(&mut fast, &world)?;
    extract(&mut slow, &world)?;
    assert_eq!(first.scene.stats.entities_visited, world.entities.len());
    assert_eq!(extract(&mut fast, &world)?.scene.stats.entities_visited, 0);

    let mut edited = (**world.entities[&material].material.as_ref().unwrap()).clone();
    edited.roughness = 0.123;
    world.set_material(material, edited.clone())?;
    let mat_snap = extract(&mut fast, &world)?;
    assert_eq!(mat_snap.scene.stats.entities_visited, 1);
    assert_eq!(mat_snap.scene.stats.instances_updated, 0);
    assert!(mat_snap.scene.materials()[&MaterialId(material)].as_ref() == &edited);
    assert!(first.scene.materials()[&MaterialId(material)].as_ref() != &edited);
    assert!(std::ptr::eq(
        mat_snap.scene.instances(),
        first.scene.instances()
    ));
    for bound in [id, another] {
        assert_eq!(
            mat_snap
                .scene
                .instances()
                .iter()
                .find(|i| i.id == bound)
                .unwrap()
                .material,
            Some(MaterialId(material))
        );
    }

    let local = Mat4::from_translation(Vec3::Y);
    for n in 0..256 {
        world.set_local(id, Mat4::from_translation(Vec3::Y * n as f32))?;
    }
    world.set_local(id, local)?;
    let moved = extract(&mut fast, &world)?;
    assert_eq!(
        (
            moved.scene.stats.entities_visited,
            moved.scene.stats.instances_updated
        ),
        (1, 1)
    );
    for (old, new) in first.scene.instances().iter().zip(moved.scene.instances()) {
        assert_eq!(Arc::ptr_eq(old, new), old.id != id);
        if old.id == id {
            assert_ne!(old.model, local);
            assert_eq!(new.model, local);
        }
    }
    let caught_up = extract(&mut slow, &world)?;
    assert_eq!(
        (
            caught_up.scene.stats.entities_visited,
            caught_up.scene.stats.instances_updated
        ),
        (2, 1)
    );
    assert!(caught_up.scene.materials()[&MaterialId(material)].as_ref() == &edited);

    // Advance fast past the retained epoch window; slow must reconcile cleanly from World.
    for i in 1..20 {
        world.set_local(id, Mat4::from_translation(Vec3::Y * i as f32))?;
        extract(&mut fast, &world)?;
    }
    let reconciled = extract(&mut slow, &world)?;
    assert_eq!(
        reconciled.scene.stats.entities_visited,
        world.entities.len()
    );
    assert_eq!(
        reconciled
            .scene
            .instances()
            .iter()
            .find(|i| i.id == id)
            .unwrap()
            .model,
        world.entities[&id].local
    );
    Ok(())
}

#[test]
fn hierarchy_light_and_structural_edits_round_trip_and_match_cold_extractor() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("lights.json");
    let mut world = World::demo();
    let parent = world.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(1., 2., 3.)),
        ..Default::default()
    });
    let instance = world
        .entities
        .iter()
        .find(|(_, e)| e.instance.is_some())
        .map(|(&id, _)| id)
        .unwrap();
    let template = world.entities[&instance].instance.clone();
    world.entities.get_mut(&instance).unwrap().parent = Some(parent);
    world.entities.get_mut(&instance).unwrap().local = Mat4::from_translation(Vec3::Z);
    let lamp = world.spawn(Entity {
        parent: Some(instance),
        light: Some(Box::new(Light::point([1., 0.5, 0.25], 4., 12.))),
        ..Default::default()
    });
    world.save(&path)?;
    let mut world = World::load(&path)?;

    let mut extractor = SceneExtractor::default();
    let initial = extract(&mut extractor, &world)?;
    assert_eq!(initial.scene.lights()[0].id, lamp);
    assert_eq!(initial.scene.lights()[0].position, Vec3::new(1., 2., 4.));
    assert_eq!(initial.scene.lights()[0].radiance, [4., 2., 1.]);

    world.set_local(parent, Mat4::from_translation(Vec3::X))?;
    let frame = extract(&mut extractor, &world)?;
    assert_eq!(frame.scene.stats.transforms_updated, 3);
    assert_eq!(frame.scene.lights()[0].position, Vec3::X + Vec3::Z);
    let cold = extract(&mut Default::default(), &world)?;
    assert_eq!(frame.scene.lights(), cold.scene.lights());
    for (a, b) in frame.scene.instances().iter().zip(cold.scene.instances()) {
        assert_eq!(a.model, b.model);
    }

    // Cyclic hierarchy is rejected both by extraction and by save.
    world.entities.get_mut(&instance).unwrap().parent = Some(lamp);
    assert!(extract(&mut extractor, &world).is_err());
    assert!(world.save(&path).is_err());
    world.entities.get_mut(&instance).unwrap().parent = None;
    assert_eq!(
        extract(&mut extractor, &world)?.scene.lights()[0].position,
        Vec3::Z
    );

    // Toggling and moving one light preserves sibling lights and emits scene light tables.
    let mut light = *world.entities[&lamp].light.as_deref().unwrap();
    light.enabled = false;
    world.set_light_instance(lamp, light, Mat4::IDENTITY)?;
    let disabled = extract(&mut extractor, &world)?;
    assert!(disabled.scene.lights().is_empty());
    let graph = Forward::default().build(&disabled)?;
    assert!(
        graph
            .resources
            .iter()
            .any(|(name, _)| name == "Scene light instances")
    );

    world.entities.remove(&lamp);
    let added = world.spawn(Entity {
        instance: template,
        ..Default::default()
    });
    let next = extract(&mut extractor, &world)?;
    assert!(!next.scene.stats.full_rebuild);
    assert!(next.scene.instances().iter().any(|i| i.id == added));

    let mut fork = world.clone();
    fork.entities.get_mut(&added).unwrap().instance = None;
    let forked = extract(&mut extractor, &fork)?;
    assert_eq!(forked.scene.stats.entities_visited, fork.entities.len());
    assert!(!forked.scene.instances().iter().any(|i| i.id == added));
    Ok(())
}

#[test]
fn shared_products_and_rig_palettes_update_without_rebuilding_unrelated_instances() -> Result<()> {
    let mut world = World::demo();
    let (&first_inst, _) = world
        .entities
        .iter()
        .find(|(_, e)| e.instance.is_some())
        .unwrap();
    let base_mesh = world.entities[&first_inst].instance.as_ref().unwrap().mesh;
    let bounds = LocalBounds::from_mesh(world.entities[&base_mesh].mesh.as_ref().unwrap())?;
    let asset = GeometryAssets {
        source_mesh: base_mesh,
        local_bounds: Some(bounds),
        shadow_mesh: Some(base_mesh),
    };
    let assets_id = world.spawn(Entity {
        geometry_assets: Some(Arc::new(asset.clone())),
        ..Default::default()
    });
    world.bind_geometry_assets(first_inst, Some(assets_id))?;

    let original = world.entities[&first_inst].instance.clone().unwrap();
    let mut weighted = world.entities[&original.mesh]
        .mesh
        .as_deref()
        .unwrap()
        .clone();
    weighted.joints = vec![[0; 4]; weighted.positions.len()];
    weighted.weights = vec![[1., 0., 0., 0.]; weighted.positions.len()];
    let topology = Arc::new(weighted.edges());
    let mesh = world.spawn(Entity {
        mesh: Some(Arc::new(weighted)),
        meshlets: Some(Arc::new(vec![Meshlet {
            triangles: vec![0],
            refined_group: None,
        }])),
        hierarchy: Some(Arc::new(vec![ClusterNode {
            meshlets: vec![0],
            center: [0.; 3],
            radius: 1.,
            error: 0.,
        }])),
        topology: Some(topology),
        ..Default::default()
    });
    let joint = world.spawn(Entity::default());
    let child = world.spawn(Entity {
        parent: Some(joint),
        ..Default::default()
    });
    let skin = world.spawn(Entity {
        skin: Some(Box::new(Skin {
            joints: vec![child],
            inverse_bind: vec![Mat4::IDENTITY],
        })),
        ..Default::default()
    });
    let mut outline = Instance::new(mesh, original.material);
    outline.outline = true;
    let outlined = world.spawn(Entity {
        instance: Some(outline),
        ..Default::default()
    });
    let rigid = Instance::new(mesh, original.material);
    let first_rigid = world.spawn(Entity {
        instance: Some(rigid.clone()),
        ..Default::default()
    });
    let binding = Entity {
        instance: Some(rigid),
        skin_binding: Some(skin),
        ..Default::default()
    };
    let first_actor = world.spawn(binding.clone());
    let second_actor = world.spawn(binding);
    world.validate()?;

    let mut extractor = SceneExtractor::default();
    let before = extract(&mut extractor, &world)?;
    let get = |scene: &RenderScene, id| {
        scene
            .instances()
            .iter()
            .find(|i| i.id == id)
            .unwrap()
            .clone()
    };
    let mesh_asset = &before.scene.meshes()[&MeshId(mesh)];
    assert_eq!(
        get(&before.scene, first_rigid).geometry_path(mesh_asset, true),
        GeometryPath::ClusterLod
    );
    assert_eq!(
        get(&before.scene, outlined).geometry_path(mesh_asset, true),
        GeometryPath::Ordinary
    );
    assert_eq!(
        get(&before.scene, first_actor).geometry_path(mesh_asset, true),
        GeometryPath::Ordinary
    );
    assert_eq!(
        before.scene.products_for(&get(&before.scene, first_inst)),
        Some(&asset)
    );

    let mut larger = asset.clone();
    larger.local_bounds = Some(LocalBounds {
        min: [-2.; 3],
        max: [2.; 3],
    });
    world.set_geometry_assets(assets_id, larger.clone())?;
    let updated_assets = extract(&mut extractor, &world)?.scene;
    assert!(!updated_assets.stats.full_rebuild);
    assert_eq!(
        (
            updated_assets.stats.entities_visited,
            updated_assets.stats.instances_updated
        ),
        (1, 0)
    );
    assert_eq!(
        updated_assets.products_for(&get(&updated_assets, first_inst)),
        Some(&larger)
    );

    world.set_local(joint, Mat4::from_translation(Vec3::X))?;
    let after = extract(&mut extractor, &world)?;
    assert_eq!(after.scene.stats.transforms_updated, 2);
    assert_eq!(after.scene.stats.palettes_updated, 1);
    assert_eq!(after.scene.stats.instances_updated, 2);
    let first = get(&after.scene, first_actor);
    let second = get(&after.scene, second_actor);
    assert!(Arc::ptr_eq(
        first.palette.as_ref().unwrap(),
        second.palette.as_ref().unwrap()
    ));
    assert_eq!(
        first.palette.as_ref().unwrap()[0],
        Mat4::from_translation(Vec3::X)
    );

    let dir = tempfile::tempdir()?;
    let save_path = dir.path().join("products.json");
    world.save(&save_path)?;
    let restored = extract(&mut SceneExtractor::default(), &World::load(&save_path)?)?.scene;
    assert_eq!(
        restored.products_for(&get(&restored, first_inst)),
        Some(&larger)
    );
    Ok(())
}

fn write_gltf_fixture(path: &Path) -> Result<()> {
    let data: [f32; 17] = [
        -1., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 1., 0., 0.,
    ];
    fs::write(path.join("mesh.bin"), bytemuck::cast_slice(&data))?;
    let document = json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],
        "nodes":[{"mesh":0},{"mesh":0,"translation":[2,0,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"byteLength":68,"uri":"mesh.bin"}],
        "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":8},{"buffer":0,"byteOffset":44,"byteLength":24}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,0,0],"max":[1,1,0]},
        {"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
        {"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}],
        "animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],"samplers":[{"input":1,"output":2,"interpolation":"LINEAR"}]}]});
    fs::write(path.join("scene.gltf"), serde_json::to_vec(&document)?)?;
    Ok(())
}

#[test]
fn gltf_import_shares_meshes_preserves_pbr_maps_and_round_trips_without_source() -> Result<()> {
    let root = tempfile::tempdir()?;
    let data = root.path().join("source");
    fs::create_dir(&data)?;
    write_gltf_fixture(&data)?;
    let gltf_path = data.join("scene.gltf");
    let mut asset: serde_json::Value = serde_json::from_slice(&fs::read(&gltf_path)?)?;
    image::save_buffer(
        data.join("channels.png"),
        &[0, 153, 51, 255],
        1,
        1,
        image::ColorType::Rgba8,
    )?;
    asset["images"] = json!([{"uri":"channels.png"}]);
    asset["textures"] = json!([{"source":0}]);
    asset["materials"] = json!([{"name":"physical","pbrMetallicRoughness":{"baseColorFactor":[0.8,0.4,0.2,1.0],"roughnessFactor":0.6,"metallicFactor":0.4,"metallicRoughnessTexture":{"index":0}},"emissiveTexture":{"index":0},"emissiveFactor":[0.4,0.2,0.1]}]);
    asset["meshes"][0]["primitives"][0]["material"] = 0.into();
    fs::write(&gltf_path, serde_json::to_vec(&asset)?)?;

    let mut w = World::default();
    let roots = import::import(&mut w, &gltf_path)?;
    let instances: Vec<_> = w
        .entities
        .values()
        .filter_map(|e| e.instance.as_ref())
        .collect();
    assert_eq!(instances.len(), 2);
    assert_eq!(instances[0].mesh, instances[1].mesh);
    let track = &w
        .entities
        .values()
        .find_map(|e| e.animation.as_ref())
        .unwrap()[0];
    assert_eq!(track.target, roots[0]);
    assert_eq!(track.times, [0., 1.]);

    let m = w
        .entities
        .values()
        .find(|e| e.name == "physical")
        .unwrap()
        .material
        .as_ref()
        .unwrap();
    let Some(PbrMap::MetallicRoughness(id)) = m.pbr_map else {
        panic!("missing imported map")
    };
    assert_eq!(
        w.entities[&id].texture.as_ref().unwrap().rgba,
        [0, 153, 51, 255]
    );
    assert_eq!(m.base_color, [0.8, 0.4, 0.2, 1.]);
    assert_eq!((m.metallic, m.roughness), (0.4, 0.6));
    assert!(m.gi_hit.reflectance.is_none());
    assert_eq!(m.surface.emission, [0.4, 0.2, 0.1]);
    assert!(m.surface.emissive.is_some());
    assert!(matches!(m.gi_hit.model, GiHitModel::Diffuse));

    let save = root.path().join("saved.json");
    w.save(&save)?;
    fs::remove_file(data.join("mesh.bin"))?;
    assert!(import::import(&mut w, &gltf_path).is_err());
    assert_eq!(
        serde_json::to_value(&w)?,
        serde_json::to_value(World::load(&save)?)?
    );
    Ok(())
}

#[test]
fn import_masked_leaf_neon_and_two_uv_garment() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    write_gltf_fixture(root)?;
    let file = root.join("scene.gltf");
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&file)?)?;
    let uv = [
        [0f32, 0.],
        [1., 0.],
        [0., 1.],
        [0.2, 0.3],
        [0.4, 0.6],
        [0.7, 0.8],
    ];
    fs::write(root.join("uv.bin"), bytemuck::cast_slice(&uv))?;
    doc["buffers"]
        .as_array_mut()
        .unwrap()
        .push(json!({"byteLength":48,"uri":"uv.bin"}));
    for k in 0..2 {
        doc["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer":1,"byteOffset":24*k,"byteLength":24}));
        doc["accessors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"bufferView":3+k,"componentType":5126,"count":3,"type":"VEC2"}));
    }
    let img = image::RgbaImage::from_fn(2, 2, |x, y| {
        image::Rgba([128, 128, 255, if x == y { 0 } else { 255 }])
    });
    img.save(root.join("surface.png"))?;
    doc["images"] = json!([{"uri":"surface.png"}]);
    doc["textures"] = json!([{"source":0}]);
    doc["materials"] = json!([
        {"name":"Leaf","alphaMode":"MASK","alphaCutoff":0.4,"doubleSided":true,"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}},
        {"name":"Neon","emissiveFactor":[0.9,0.3,0.1],"emissiveTexture":{"index":0}},
        {"name":"Garment","pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0,"texCoord":1}},"normalTexture":{"index":0,"texCoord":1}}]);
    doc["meshes"][0]["primitives"] = (0..3)
        .map(|m| json!({"attributes":{"POSITION":0,"TEXCOORD_0":3,"TEXCOORD_1":4},"material":m}))
        .collect();
    fs::write(&file, serde_json::to_vec(&doc)?)?;
    let mut w = World::default();
    import::import(&mut w, &file)?;
    w.validate()?;
    let mat = |name: &str| {
        w.entities
            .values()
            .find(|e| e.name == name)
            .unwrap()
            .material
            .as_ref()
            .unwrap()
    };
    assert!(matches!(mat("Leaf").alpha_mode,AlphaMode::Mask{cutoff} if cutoff==0.4));
    assert_eq!(mat("Neon").surface.emission, [0.9, 0.3, 0.1]);
    assert!(mat("Garment").surface.secondary_normal && mat("Garment").surface.secondary_mr);
    let v = w
        .entities
        .values()
        .find_map(|e| e.surface_vertices.as_ref())
        .unwrap();
    assert_eq!(v.secondary_uv, uv[3..]);
    Ok(())
}
