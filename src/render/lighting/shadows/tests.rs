use super::*;
use crate::{
    rdg::Storage,
    render::Camera,
    scene::{Entity, Instance, World, regions::Proxy},
};

fn compute(
    g: &mut FrameGraph,
    name: &str,
    shader: &'static [u8],
    bindings: &[(Resource, Access)],
    push: &[u8],
    groups: [u32; 3],
) {
    g.pass(
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings: bindings.to_vec(),
                push: push.to_vec(),
            },
            groups,
        },
    );
}

fn trees(list: &[(u64, Vec3)]) -> ProxySet {
    Arc::new(vec![crate::scene::regions::ProxyBlock::new(
        [0; 2],
        list.iter()
            .map(|&(id, pos)| Proxy {
                appearance: Default::default(),
                interest_cell: None,
                id,
                mesh: 1,
                model: Mat4::from_translation(pos),
            })
            .collect::<Vec<_>>(),
    )])
}

fn probe_receiver_visibility(
    gpu: &mut crate::rhi::Backend,
    workers: &rayon::ThreadPool,
    receiver: Vec3,
    install_map: impl FnOnce(&mut FrameGraph, Resource, Resource) -> Result<VirtualShadowMap>,
) -> Result<(u32, u64, u64)> {
    probe_filter(gpu, workers, receiver.extend(1.), install_map)
}
fn probe_filter(
    gpu: &mut crate::rhi::Backend,
    workers: &rayon::ThreadPool,
    receiver: glam::Vec4,
    install_map: impl FnOnce(&mut FrameGraph, Resource, Resource) -> Result<VirtualShadowMap>,
) -> Result<(u32, u64, u64)> {
    let extent = [33u32, 33];
    let mut g = FrameGraph::new(extent);
    g.display_extent = Some([1, 1]);
    let far = g.input(
        "Sky depth",
        bytemuck::cast_slice(&vec![0f32; 33 * 33]).to_vec(),
    );
    let depth = g.resource("Test scene depth", Storage::Depth);
    g.pass(
        "Clear depth",
        Op::WritePixels {
            buffer: far,
            image: depth,
        },
    );
    let stats = g.input("Shadow counters", vec![0; 116]);
    let map = install_map(&mut g, depth, stats)?;
    let pts = g.input(
        "Receiver",
        bytemuck::bytes_of(&receiver.to_array()).to_vec(),
    );
    let result = g.input("Visibility at receiver", vec![0; 4]);
    compute(
        &mut g,
        "Read virtual shadow at receiver",
        spv!("vsm_probe.comp"),
        &[
            (map.frame, R),
            (map.table, R),
            (map.pool, R),
            (pts, R),
            (result, W),
        ],
        &[],
        [1, 1, 1],
    );
    g.pass(
        "Read VSM counters",
        Op::Counters {
            buffer: stats,
            first: 22,
            labels: vec!["hits", "updates"],
        },
    );
    g.set_output(result);
    let f = gpu.execute(g.compile()?, workers)?;
    let v = u32::from_ne_bytes(f.pixels.try_into().unwrap());
    Ok((v, f.counters["hits"], f.counters["updates"]))
}

#[test]
fn absolute_page_versions_follow_caster_footprints() -> Result<()> {
    let mut c = ProxyCasters::default();
    let cfg = c.cfg;
    let far = Vec3::X * 40.;
    c.refresh(&trees(&[(1, Vec3::ZERO), (2, far)]), 1, [0; 2])?;
    let initial = c.revision;
    c.refresh(&trees(&[(2, far), (1, Vec3::ZERO)]), 1, [0; 2])?;
    assert_eq!(c.revision, initial);
    let key = |w| {
        let xy = cfg.page_xy(
            cfg.light_space()
                .transform_point3(w + 4. * Vec3::Y)
                .truncate(),
            0,
        );
        (0, xy.x, xy.y)
    };
    c.refresh(&trees(&[(1, Vec3::X * 0.1), (2, far)]), 1, [0; 2])?;
    assert_ne!(c.bins[&key(Vec3::ZERO)].revision, initial);
    assert_eq!(c.bins[&key(far)].revision, initial);
    c.refresh(&trees(&[(2, far)]), 1, [0; 2])?;
    assert!(!c.bins.contains_key(&key(Vec3::ZERO)));
    assert_eq!(c.bins[&key(far)].revision, initial);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn shadow_allocator_preserves_coarse_coverage_under_pressure() -> Result<()> {
    let mut gpu = crate::rhi::Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    for (hits, updates) in [(0, 80), (80, 48), (128, 0)] {
        let mut g = FrameGraph::new([PAGES as u32, 1]);
        let mut config = vec![0u32; 32 + LEVELS * 4];
        config.extend([GRID as u32, TILE as u32, SLOTS as u32, 80]);
        let frame = g.input("clipmaps", bytemuck::cast_slice(&config).to_vec());
        let requests = g.input("requested", vec![255; PAGES / 8]);
        let bins = g.input(
            "casters",
            bytemuck::cast_slice(&vec![[0u32, 1, 1, 0]; PAGES]).to_vec(),
        );
        let tags = g.geometry_history("cached keys", 0x71, SLOTS * 16);
        let table = g.input("page table", vec![0; PAGES * 4]);
        let dirty = g.local_buffer("dirty", SLOTS * 8);
        let args = g.input("dispatch", vec![0; 24]);
        let stats = g.input("stats", vec![0; 116]);
        compute(
            &mut g,
            "allocate",
            spv!("vsm_allocate.comp"),
            &[
                (frame, R),
                (requests, R),
                (bins, R),
                (tags, RW),
                (table, W),
                (dirty, W),
                (args, W),
                (stats, RW),
            ],
            &[],
            [1, 1, 1],
        );
        g.pass(
            "counters",
            Op::Counters {
                buffer: stats,
                first: 21,
                labels: vec!["requests", "hits", "updates", "empty", "deferred"],
            },
        );
        g.set_output(table);
        let f = gpu.execute(g.compile()?, &workers)?;
        assert_eq!(f.counters["hits"], hits);
        assert_eq!(f.counters["updates"], updates);
        assert_eq!(f.counters["deferred"], PAGES as u64 - hits - updates);
        let slots: Vec<_> = f
            .pixels
            .chunks_exact(4)
            .map(|v| u32::from_ne_bytes(v.try_into().unwrap()))
            .collect();
        assert!(
            slots[(LEVELS - 1) * GRID * GRID..]
                .iter()
                .all(|&s| s > 0 && s <= SLOTS as u32)
        );
        let assigned: std::collections::BTreeSet<_> =
            slots.into_iter().filter(|&s| s != 0).collect();
        assert_eq!(assigned.len() as u64, hits + updates);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn virtual_shadow_pages_survive_camera_motion_and_invalidate_changed_casters() -> Result<()> {
    let mut cache = ProxyCasters::default();
    let gpu = &mut crate::rhi::Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let sun = Vec3::new(-0.35, 0.82, 0.51);
    let point = Vec3::Y * 4. - sun * (4. / sun.y);
    let mut camera = Camera {
        near_floor: 0.,
        target: point,
        distance: 7.,
        pitch: 0.8,
        yaw: 0.,
    };
    let mut render = |camera: Camera, trees: ProxySet| -> Result<(u32, u64, u64)> {
        let mut snap = Snapshot::new(
            &World::default(),
            camera,
            [33, 33],
            Arc::new(crate::render::MaterialPrograms::default()),
        )?;
        snap.region_proxies = trees;
        probe_receiver_visibility(gpu, &workers, point, |g, depth, stats| {
            cache.install(g, &snap, 1, 7, (depth, None), Some(stats))
        })
    };
    let occluder = trees(&[(1, Vec3::ZERO)]);
    let (shade, _, dirty) = render(camera, occluder.clone())?;
    assert_eq!(shade & 511, 256 + 57);
    assert!(dirty > 0);
    let (_, hits, dirty) = render(camera, occluder.clone())?;
    assert!(hits > 0);
    assert_eq!(dirty, 0);
    camera.target.x += 1.;
    let (shade, hits, _) = render(camera, occluder)?;
    assert_eq!(shade & 511, 256 + 57);
    assert!(hits > 0);
    let (lit, _, _) = render(camera, trees(&[(1, Vec3::X * 15.)]))?;
    assert_eq!(lit & 511, 256 + 100);
    let (shade, _, dirty) = render(camera, trees(&[(1, Vec3::ZERO)]))?;
    assert_eq!(shade & 511, 256 + 57);
    assert!(dirty > 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn triangle_vsm_casters_occlude_receivers_and_cache_unchanged_poses() -> Result<()> {
    let cfg = VsmConfig::default();
    let mut casters = TriangleCasters::new(cfg);
    let gpu = &mut crate::rhi::Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let sun = cfg.sun_direction;
    let blocker_pos = Vec3::new(0.0, 2.0, 0.0);
    let receiver = blocker_pos - sun * (2.0 / sun.y);
    let camera = Camera {
        near_floor: 0.,
        target: receiver,
        distance: 7.,
        pitch: 0.8,
        yaw: 0.,
    };
    let mut world = World::default();
    let cube = world.spawn(Entity {
        mesh: Some(Arc::new(crate::assets::primitives::cube())),
        ..Default::default()
    });
    let mat = world.spawn(Entity {
        material: Some(Default::default()),
        ..Default::default()
    });
    let actor = world.spawn(Entity {
        local: Mat4::from_translation(blocker_pos),
        instance: Some(Instance::new(cube, Some(mat))),
        ..Default::default()
    });
    world.validate()?;
    let mut extractor = crate::render::SceneExtractor::default();
    let programs = Arc::new(crate::render::MaterialPrograms::default());

    let mut probe = |world: &World| -> Result<(u32, u64, u64)> {
        let snap = extractor.snapshot(world, camera, [33, 33], programs.clone())?;
        probe_receiver_visibility(gpu, &workers, receiver, |g, depth, stats| {
            casters.install(g, &snap, 99, |_| true, (depth, None), Some(stats))
        })
    };

    let (shadowed, hits, updates) = probe(&world)?;
    assert_eq!(shadowed & 511, 256 + 57);
    assert!(hits == 0 && updates > 0);
    let (cached_val, hits, updates) = probe(&world)?;
    assert_eq!(cached_val & 511, 256 + 57);
    assert!(hits > 0 && updates == 0);
    use crate::scene::{AlphaMode, Material};
    for (alpha_mode, expected) in [
        (AlphaMode::Blend, 100),
        (AlphaMode::Mask { cutoff: 0.6 }, 100),
        (AlphaMode::Mask { cutoff: 0.5 }, 57),
        (AlphaMode::Opaque, 57),
    ] {
        world.set_material(
            mat,
            Material {
                base_color: [1., 1., 1., 0.5],
                alpha_mode,
                ..Default::default()
            },
        )?;
        assert_eq!(probe(&world)?.0 & 511, 256 + expected, "{alpha_mode:?}");
    }
    world.set_local(actor, Mat4::from_translation(Vec3::X * 30.0))?;
    let (lit, _, _) = probe(&world)?;
    assert_eq!(lit & 511, 256 + 100);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn gpu_skinned_vsm_casters_occlude_receivers_cache_poses_and_invalidate_on_motion() -> Result<()> {
    let cfg = VsmConfig::default();
    let mut casters = TriangleCasters::new(cfg);
    let gpu = &mut crate::rhi::Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let sun = cfg.sun_direction;
    let blocker_pos = Vec3::new(0.0, 2.0, 0.0);
    let receiver = blocker_pos - sun * (2.0 / sun.y);
    let camera = Camera {
        near_floor: 0.,
        target: receiver,
        distance: 7.,
        pitch: 0.8,
        yaw: 0.,
    };
    let mut world = World::default();
    let base_cube = crate::assets::primitives::cube();
    let cube = world.spawn(Entity {
        mesh: Some(Arc::new(base_cube.clone())),
        ..Default::default()
    });
    let actor = world.spawn(Entity {
        local: Mat4::from_translation(blocker_pos),
        instance: Some(Instance::new(cube, None)),
        ..Default::default()
    });
    world.validate()?;
    let mut extractor = crate::render::SceneExtractor::default();
    let programs = Arc::new(crate::render::MaterialPrograms::default());

    let mut probe = |world: &World| -> Result<(u32, u64, u64)> {
        let snap = extractor.snapshot(world, camera, [33, 33], programs.clone())?;
        probe_receiver_visibility(gpu, &workers, receiver, |g, depth, stats| {
            let inst = &snap.scene.instances[0];
            let mut posed = base_cube.clone();
            for p in &mut posed.positions {
                *p = inst.model.transform_point3((*p).into()).to_array();
            }
            let (verts, faces) = crate::render::visibility_mesh(&posed);
            let v_buf = g.input(
                "Test GPU skinned verts",
                bytemuck::cast_slice(&verts).to_vec(),
            );
            let f_buf = g.input(
                "Test GPU skinned faces",
                bytemuck::cast_slice(&faces).to_vec(),
            );
            g.geometry.skinned_surfaces.insert(
                inst.id,
                crate::render::SurfaceBuffers {
                    vertex_count: verts.len() as u32,
                    ..crate::render::SurfaceBuffers::new(
                        v_buf,
                        f_buf,
                        faces.len() as u32,
                        Mat4::IDENTITY,
                    )
                },
            );
            casters.install(g, &snap, 101, |_| true, (depth, None), Some(stats))
        })
    };

    let (shadowed, hits, updates) = probe(&world)?;
    assert_eq!(shadowed & 511, 256 + 57);
    assert!(hits == 0 && updates > 0);
    let (cached_val, hits, updates) = probe(&world)?;
    assert_eq!(cached_val & 511, 256 + 57);
    assert!(hits > 0 && updates == 0);
    world.entities.get_mut(&actor).unwrap().local = Mat4::from_translation(Vec3::X * 30.0);
    let (lit, _, _) = probe(&world)?;
    assert_eq!(lit & 511, 256 + 100);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn streamed_regional_caster_appears_reloads_moves_and_retires() -> Result<()> {
    use crate::scene::{Entity, Instance};
    let cache = RegionalCasters::new(
        VsmConfig {
            base_metres: 1.,
            sun_direction: Vec3::Y,
            max_updates: 64,
            ..Default::default()
        },
        Default::default(),
        Default::default(),
        32,
    )?;
    let mut gpu = crate::rhi::Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut world = World::default();
    let mut extractor = crate::render::SceneExtractor::default();
    // The target is below this elevated blocker. The shadow map gathers from the full snapshot.
    let camera = Camera {
        target: Vec3::ZERO,
        distance: 4.,
        pitch: 0.55,
        ..Default::default()
    };
    let mut probe = |world: &World| -> Result<_> {
        let snap = extractor.snapshot(world, camera, [33, 33], Default::default())?;
        probe_filter(
            &mut gpu,
            &workers,
            Vec3::ZERO.extend(0.),
            |g, depth, stats| cache.map(g, &snap, depth, stats),
        )
    };
    assert_eq!(probe(&world)?.0 & 255, 100);
    let cube = Arc::new(crate::assets::primitives::cube());
    let mesh = world.spawn(Entity {
        mesh: Some(cube.clone()),
        ..Default::default()
    });
    let actor = world.spawn(Entity {
        local: Mat4::from_translation(Vec3::Y * 8.),
        instance: Some(Instance::new(mesh, None)),
        ..Default::default()
    });
    assert_eq!(probe(&world)?.0 & 255, 57);
    assert_eq!(probe(&world)?.2, 0);
    let mut moved_mesh = (*cube).clone();
    for p in &mut moved_mesh.positions {
        p[0] += 12.;
    }
    world.entities.get_mut(&mesh).unwrap().mesh = Some(Arc::new(moved_mesh));
    assert_eq!(probe(&world)?.0 & 255, 100);
    world.entities.get_mut(&mesh).unwrap().mesh = Some(cube);
    assert_eq!(probe(&world)?.0 & 255, 57);
    world
        .entities
        .get_mut(&actor)
        .unwrap()
        .components
        .insert(RECEIVER_ONLY.into(), true.into());
    assert_eq!(probe(&world)?.0 & 255, 100);
    world
        .entities
        .get_mut(&actor)
        .unwrap()
        .components
        .remove(RECEIVER_ONLY);
    assert_eq!(probe(&world)?.0 & 255, 57);
    let instance = world.entities.remove(&actor).unwrap();
    let asset = world.entities.remove(&mesh).unwrap();
    assert_eq!(probe(&world)?.0 & 255, 100);
    world.entities.insert(mesh, asset);
    world.entities.insert(actor, instance);
    assert_eq!(probe(&world)?.0 & 255, 57);
    world.entities.remove(&actor);
    world.entities.remove(&mesh);

    // Publish and retire the same cooked building through the real sector I/O worker.
    use crate::scene::regions::{Residency, VisualAsset, VisualPart, VisualSector, WorldIndex};
    let directory = tempfile::tempdir()?;
    let source = directory.path().join("building.clod");
    crate::render::clusters::archive::cook_and_save(
        &source,
        crate::assets::primitives::cube(),
        None,
        false,
    )?;
    let material = world.spawn(Entity {
        material: Some(Default::default()),
        ..Default::default()
    });
    let mut index = WorldIndex::cook(directory.path(), vec![], [])?;
    index.set_visual_sectors(
        16.,
        vec![VisualSector {
            cell: [0, 0],
            bounds: [-1., -1., 1., 1.],
            parts: vec![VisualPart {
                name: "Streamed building".into(),
                asset: VisualAsset::cook_cluster(directory.path(), &source)?,
                local: Mat4::from_translation(Vec3::Y * 8.),
                material,
                components: Default::default(),
            }],
        }],
    )?;
    world.regions = Some(Arc::new(index));
    let mut residency = Residency::open(&world)?.unwrap();
    for (position, expected, shade) in [
        (Vec3::ZERO, 1, 57),
        (Vec3::X * 2048., 0, 100),
        (Vec3::ZERO, 1, 57),
    ] {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            residency.advance(&mut world, &[position], &[])?;
            let counts = residency.counts();
            assert_eq!(counts.failed_pages, 0);
            if counts.visual_sectors == expected {
                break;
            }
            anyhow::ensure!(
                std::time::Instant::now() < deadline,
                "building sector did not settle"
            );
            std::thread::yield_now();
        }
        assert_eq!(probe(&world)?.0 & 255, shade);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan descriptor heaps"]
fn regional_sun_survives_identity_handoffs_and_fades_at_clip_boundary() -> Result<()> {
    use crate::render::MeshId;
    let cfg = VsmConfig {
        base_metres: 1.,
        sun_direction: Vec3::Y,
        max_updates: 64,
        ..Default::default()
    };
    let id = MeshId(7);
    let cache = RegionalCasters::new(
        cfg,
        [(1, id)].into(),
        [(id, Arc::new(crate::assets::primitives::cube()))].into(),
        32,
    )?;
    let gpu = &mut crate::rhi::Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let world = World::default();
    let mut probe = |distance: f32, proxy_id: u64| -> Result<(u32, u64, u64)> {
        let camera = Camera {
            near_floor: 0.,
            target: Vec3::ZERO,
            distance,
            pitch: 0.2,
            yaw: std::f32::consts::FRAC_PI_2,
        };
        let mut snap = Snapshot::new(
            &world,
            camera,
            [33, 33],
            Arc::new(crate::render::MaterialPrograms::default()),
        )?;
        snap.region_proxies = trees(&[(proxy_id, Vec3::Y * 2.)]);
        probe_filter(gpu, &workers, Vec3::ZERO.extend(0.), |g, depth, stats| {
            cache.map(g, &snap, depth, stats)
        })
    };
    let (first, _, _) = probe(6., 3)?;
    let (handoff, hits, dirty) = probe(6., 7)?;
    assert_eq!(first & 255, 57);
    assert_eq!(handoff, first);
    assert!(hits > 0);
    assert_eq!(
        dirty, 0,
        "replacing a placement ID with the same silhouette invalidated a cached page"
    );
    let mut previous = 57;
    let mut max_delta = 0;
    for step in 0..=92 {
        let (value, _, _) = probe(6. + step as f32 * 0.5, 8 + step)?;
        let shade = value & 255;
        max_delta = max_delta.max(shade.abs_diff(previous));
        if step < 44 {
            assert_eq!(shade, 57, "interior ground shadow vanished at step {step}");
        }
        previous = shade;
    }
    assert_eq!(previous, 100);
    assert!(
        max_delta <= 4,
        "one step changed visibility by {max_delta}%"
    );
    eprintln!(
        "fixed ground receiver: 93 clip positions, visibility 57..100%, largest step {max_delta} points, handoff dirty={dirty}, hits={hits}"
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4"]
fn regional_vsm_preserves_cached_pages_with_zero_dirty_across_floating_origin_rebase() -> Result<()>
{
    use crate::render::MeshId;
    let cfg = VsmConfig {
        base_metres: 8.,
        sun_direction: Vec3::new(-0.3, -0.85, 0.42).normalize(),
        max_updates: 64,
        ..Default::default()
    };
    let id = MeshId(11);
    let cache = RegionalCasters::new(
        cfg,
        [(1, id)].into(),
        [(id, Arc::new(crate::assets::primitives::cube()))].into(),
        32,
    )?;
    let gpu = &mut crate::rhi::Backend::open()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let world = World::default();

    let trees = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
        [10, -20],
        [Proxy {
            appearance: Default::default(),
            id: 99,
            mesh: 1,
            model: Mat4::from_translation(Vec3::new(1040., 2., -500.)),
            interest_cell: None,
        }],
    )]);
    let mut run = |origin: [i64; 2], shift: Vec3| -> Result<(u32, u64, u64)> {
        let camera = Camera {
            near_floor: 0.1,
            target: Vec3::new(1040., 0., -500.) - shift,
            distance: 10.,
            pitch: 0.35,
            yaw: 0.5,
        };
        let mut snap = Snapshot::new(
            &world,
            camera,
            [33, 33],
            Arc::new(crate::render::MaterialPrograms::default()),
        )?;
        snap.region_origin = origin;
        snap.region_proxies = trees.clone();
        let receiver = (Vec3::new(1040.7, 0., -501.) - shift).extend(0.);
        probe_filter(gpu, &workers, receiver, |g, depth, stats| {
            let result = cache.map(g, &snap, depth, stats)?;
            if shift != Vec3::ZERO {
                assert_eq!(g.shadows.shadow_proxy_pages, 0);
            }
            Ok(result)
        })
    };

    let origin_a = [10, -20];
    let (vis_a, _, dirty_a) = run(origin_a, Vec3::ZERO)?;
    assert!(
        dirty_a > 0,
        "initial cold VSM frame must rasterize dirty pages"
    );

    let origin_b = [42, -4];
    let shift = crate::scene::regions::cell_offset(origin_b, origin_a);
    let (vis_b, hits_b, dirty_b) = run(origin_b, shift)?;
    assert_eq!(
        dirty_b, 0,
        "floating-origin rebase must reuse cached VSM pages with zero dirty updates"
    );
    assert!(hits_b > 0);
    assert_eq!(
        vis_b, vis_a,
        "shadow visibility must match identically across rebase"
    );
    Ok(())
}
