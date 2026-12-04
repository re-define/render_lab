//! Reproducible source recipes for the three checked-in triangle page packages.
use super::*;
use crate::render::clusters::archive;

pub(super) const WARDEN: &str = "assets/characters/highland-warden/warden.clod";

/// Rebuild the Highlands page packages after editing the scan sources or the warden recipe.
pub fn cook_assets() -> Result<()> {
    for id in ["boulder_01", "tree_stump_01"] {
        let base = Path::new("assets/environments").join(id);
        let mut w = World::default();
        crate::import::import(&mut w, &base.join(format!("{id}.gltf")))?;
        let mut meshes = w.entities.values().filter_map(|e| e.mesh.as_deref());
        let mesh = meshes.next().context("scan has no mesh")?.clone();
        ensure!(meshes.next().is_none(), "scan must have one primitive");
        let faces = mesh.indices.len() / 3;
        let result = archive::cook_and_save(&base.join(format!("{id}.clod")), mesh, None, false)?;
        println!(
            "{id}: {faces} source triangles, {} refinement units, {} pages",
            result.streamed_units, result.streamed_pages
        );
    }
    let mesh = windward::residents::worker_rig::workwear_mesh(&primitives::sphere(18, 12), false);
    let faces = mesh.indices.len() / 3;
    std::fs::create_dir_all(Path::new(WARDEN).parent().unwrap())?;
    let result = archive::cook_and_save(Path::new(WARDEN), mesh, None, true)?;
    println!(
        "warden: {faces} source triangles, {} refinement units, {} pages",
        result.streamed_units, result.streamed_pages
    );
    Ok(())
}

pub(super) fn spawn(w: &mut World, id: &str) -> Result<(Id, Id)> {
    let base = format!("assets/environments/{id}");
    let path = format!("{base}/{id}.clod");
    let mesh = archive::load(Path::new(&path))?.spawn_archived(w, id, &path);
    let tex = |w: &mut World, channel: &str| {
        spawn_image_texture(w, id, &format!("{base}/textures/{id}_{channel}_1k.jpg"))
    };
    let color = tex(w, "diff")?;
    let arm = tex(w, "arm")?;
    let material = w.spawn(Entity {
        name: format!("{id} scanned surface"),
        material: Some(Material {
            shading: Shading::Pbr,
            base_color: [1.; 4],
            texture: Some(color),
            pbr_map: Some(PbrMap::MetallicRoughness(arm)),
            metallic: 0.,
            roughness: 1.,
            gi_hit: GiHitMaterial {
                two_sided: true,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    });
    Ok((mesh, material))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{Camera, Forward, Snapshot, Technique, clusters::ClusterLod};

    #[test]
    #[ignore = "requires Vulkan mesh shader"]
    fn gpu_warden_poses_survive_root_fallback_and_refinement() -> Result<()> {
        let asset = archive::load(Path::new(WARDEN))?;
        let units = asset.summary.streamed_units;
        assert!(units > 0 && asset.summary.streamed_pages > 0);
        let mut world = World::default();
        let mesh = asset.spawn_into(&mut world, "Shared skin");
        let material = world.spawn(Entity {
            material: Some(Material {
                base_color: [0.15, 0.9, 0.28, 1.],
                ..Default::default()
            }),
            ..Default::default()
        });
        let mut moving = 0;
        for actor in 0..2 {
            let origin = Vec3::X * (actor as f32 - 0.5) * 1.3;
            let bones: Vec<_> = (0..11)
                .map(|_| {
                    world.spawn(Entity {
                        local: Mat4::from_translation(origin),
                        ..Default::default()
                    })
                })
                .collect();
            moving = bones[1];
            let skin = world.spawn(Entity {
                skin: Some(crate::scene::Skin {
                    joints: bones,
                    inverse_bind: vec![Mat4::IDENTITY; 11],
                }),
                ..Default::default()
            });
            world.spawn(Entity {
                local: Mat4::from_translation(Vec3::X * 200.),
                instance: Some(Instance::new(mesh, Some(material))),
                skin_binding: Some(skin),
                ..Default::default()
            });
        }
        world.spawn(Entity {
            components: [(clusters::SETTING.into(), 0.0.into())].into(),
            ..Default::default()
        });
        let budget = StreamBudgetConfig {
            requests: 16,
            upload_pages: 2,
            in_flight: 16,
            pool_pages: 40,
            ..Default::default()
        };
        clusters::set_stream_budget(&mut world, budget)?;
        let camera = Camera {
            target: Vec3::Y * 0.9,
            distance: 3.3,
            pitch: 0.05,
            yaw: 0.3,
            ..Default::default()
        };
        let snap = |w: &World| {
            crate::render::SceneExtractor::from_registry(crate::experiments::snapshot_registry())
                .snapshot(w, camera, [256, 192], Default::default())
        };
        let mut gpu = crate::rhi::Backend::open()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let draw = |gpu: &mut crate::rhi::Backend, t: &dyn Technique, s: &Snapshot| {
            gpu.execute(t.build(s)?.compile()?, &pool)
        };
        let technique = ClusterLod::default();
        let view = snap(&world)?;
        let cold = draw(&mut gpu, &technique, &view)?;
        assert_eq!(cold.counters["Virtual cluster units resident"], 0);
        assert_eq!(cold.counters["Frustum instances"], 2);
        assert!(
            cold.counters["PBR pixels"] > 500,
            "cold frame {:?}, eye {:?}",
            cold.counters,
            view.camera.eye()
        );
        world.set_local(moving, Mat4::from_translation(Vec3::new(1.12, 0.16, 0.)))?;
        let view = snap(&world)?;
        let mut last = draw(&mut gpu, &technique, &view)?;
        for _ in 0..100 {
            assert!(last.counters["Virtual cluster page uploads"] <= 2);
            assert!(last.counters["PBR pixels"] > 500);
            if last.counters["Virtual cluster units resident"] == units as u64 {
                break;
            }
            last = draw(&mut gpu, &technique, &view)?;
        }
        assert_eq!(
            last.counters["Virtual cluster units resident"],
            units as u64
        );
        let raw =
            windward::residents::worker_rig::workwear_mesh(&primitives::sphere(18, 12), false);
        let raw_id = world.spawn(Entity {
            mesh: Some(Arc::new(raw)),
            ..Default::default()
        });
        let mut reference = world.clone();
        for row in reference.entities.values_mut() {
            if let Some(i) = &mut row.instance {
                i.mesh = raw_id;
            }
        }
        reference.set_typed_component(
            raw_id,
            crate::render::SkinnedLodSettings::KEY,
            crate::render::SkinnedLodSettings {
                enabled: false,
                ..Default::default()
            },
        );
        let ordinary = draw(&mut gpu, &Forward::default(), &snap(&reference)?)?;
        let mismatch = ordinary
            .pixels
            .chunks_exact(4)
            .zip(last.pixels.chunks_exact(4))
            .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 3))
            .count();
        assert!(
            mismatch < 80,
            "{mismatch} pixels differ from source-mesh skinning; final and reference coverage {} / {}",
            last.counters["PBR pixels"],
            ordinary.counters["PBR pixels"]
        );
        clusters::set_stream_budget(
            &mut world,
            StreamBudgetConfig {
                pool_pages: 0,
                ..budget
            },
        )?;
        let posed_root = draw(&mut gpu, &ClusterLod::default(), &snap(&world)?)?;
        let changed = cold
            .pixels
            .chunks_exact(4)
            .zip(posed_root.pixels.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert!(changed > 100, "the pinned cut must animate");
        use crate::render::post::{DebugView, Sequence, Settings};
        let technique: Arc<dyn Technique> = Arc::new(ClusterLod::default());
        let mut seq = Sequence::default();
        let mut settings = Settings::default();
        settings.select_view(DebugView::Motion);
        let mut prior = snap(&world)?;
        seq.assign(settings, &technique, &mut prior);
        draw(&mut gpu, technique.as_ref(), &prior)?;
        world.set_local(moving, Mat4::from_translation(Vec3::new(0.65, 0., 0.)))?;
        let mut now = snap(&world)?;
        seq.assign(settings, &technique, &mut now);
        let mut graph = technique.build(&now)?;
        let index = graph
            .resources
            .iter()
            .position(|(n, _)| n == "Visibility motion and history correspondence")
            .context("missing cluster skin motion")?;
        graph.display_extent = Some([256 * 6, 192]);
        graph.set_output(crate::rdg::Resource(index));
        let raw = gpu.execute(graph.compile()?, &pool)?.pixels;
        let mut tracked_motion = 0;
        for sample in raw.chunks_exact(24) {
            let words = bytemuck::pod_read_unaligned::<[u32; 6]>(sample);
            if words[4] & 3 == 2
                && words[3] == words[4]
                && words[5] & 1 != 0
                && f32::from_bits(words[2]) >= 0.
                && f32::from_bits(words[0]).abs() > 1.
            {
                tracked_motion += 1;
            }
        }
        assert!(
            tracked_motion > 20,
            "missing per-joint previous-frame motion ({tracked_motion} pixels)"
        );
        Ok(())
    }
}
