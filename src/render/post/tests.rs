use super::*;
use crate::{rdg::Op, render::Forward, scene::World};

#[test]
fn regional_identity_directory_resolves_collisions_and_duplicate_tags() -> Result<()> {
    use crate::scene::regions::{Proxy, ProxyBlock};
    let row = |id, mesh| Proxy {
        appearance: Default::default(),
        id,
        mesh,
        model: glam::Mat4::IDENTITY,
        interest_cell: None,
    };
    let mut view = Snapshot::new(
        &World::default(),
        Camera::default(),
        [32, 32],
        Default::default(),
    )?;
    view.region_proxies = Arc::new(vec![
        ProxyBlock::new([0; 2], [row(257, 8), row(u64::MAX, 4)]),
        ProxyBlock::new([1, 0], [row(258, 8), row(257, 4), row(257, 4)]),
    ]);
    let history = RegionHistory::capture(&view, None);
    assert_eq!(history.find(257, None), Some([1, 2]));
    assert_eq!(history.find(257, Some(8)), Some([0, 0]));
    assert_eq!(history.find(257, Some(4)), Some([1, 2]));
    assert_eq!(history.find(258, Some(4)), None);
    assert_eq!(history.find(u64::MAX, None), Some([0, 1]));
    Ok(())
}

#[test]
fn regional_history_follows_identity_across_reordering_and_drops_absent_surfaces() -> Result<()> {
    use crate::scene::regions::Proxy;
    use glam::{Mat4, Vec3};
    let world = World::demo();
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut sequence = Sequence::default();
    let mut settings = Settings::default();
    settings.select(Mode::Taa);
    let mut snapshot = Snapshot::new(&world, Camera::default(), [96, 96], Default::default())?;
    let proxy = |id, x| Proxy {
        appearance: Default::default(),
        interest_cell: None,
        id,
        mesh: 7,
        model: Mat4::from_translation(Vec3::X * x),
    };
    snapshot.region_proxies = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
        [0; 2],
        [proxy(1, 1.), proxy(2, 2.)],
    )]);
    sequence.assign(settings, &technique, &mut snapshot);
    let first = snapshot.temporal.as_ref().unwrap().region_history(2, 7)?;
    let prev_token = first.tokens[0];
    snapshot.region_proxies = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
        [0; 2],
        [proxy(2, 3.), proxy(3, 1.)],
    )]);
    sequence.assign(settings, &technique, &mut snapshot);
    let history = snapshot.temporal.as_ref().unwrap();
    let kept = history.region_history(2, 7)?;
    assert_eq!(kept.tokens[1], prev_token);
    assert_eq!(kept.previous_model, Some(proxy(2, 2.).model));
    assert_eq!(history.region_history(3, 7)?.tokens[1], 0);
    Ok(())
}

#[test]
fn frontend_resets_jitter_on_a_cut_and_exposes_resolved_output() -> Result<()> {
    let world = World::demo();
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut context = Sequence::default();
    let mut settings = Settings::default();
    settings.select(Mode::Taa);
    let mut build = |camera, extent| -> Result<_> {
        let mut view = Snapshot::new(&world, camera, extent, Default::default())?;
        context.assign(settings, &technique, &mut view);
        let frame = view.temporal.as_ref().unwrap();
        let mut graph = technique.build(&view)?;
        let output = graph.present()?;
        let plan = graph.compile()?;
        let resolve = plan
            .graph()
            .passes
            .iter()
            .position(|pass| pass.name == "Temporal AA resolve")
            .unwrap();
        let present = plan
            .steps()
            .iter()
            .find(|step| matches!(plan.graph().passes[step.index].op, Op::Present(_)))
            .unwrap();
        let tone_map = plan
            .steps()
            .iter()
            .find(|s| plan.graph().passes[s.index].name == "Tone map linear scene color")
            .unwrap();
        assert!(tone_map.parents.contains(&resolve));
        assert!(present.parents.contains(&tone_map.index));
        assert_eq!(
            plan.graph().resources[output.0].0,
            "Tone-mapped BGRA pixels"
        );
        let bindings = &plan.graph().passes[resolve].op.program().unwrap().bindings;
        let prev_history = bindings[4].0;
        let next_history = bindings[7].0;
        Ok((
            frame.key,
            frame.jitter,
            plan.graph().history_key(prev_history).unwrap(),
            plan.graph().history_key(next_history).unwrap(),
        ))
    };
    let camera = Camera::default();
    let first = build(camera, [128, 80])?;
    let second = build(camera, [128, 80])?;
    assert_eq!(first.0, second.0);
    assert_ne!(first.1, second.1);
    assert_eq!(second.2, first.3);
    assert_eq!(second.3, first.2);
    let mut moved = camera;
    moved.look(2., 0.);
    let cut = build(moved, [128, 80])?;
    assert_ne!(cut.0, second.0);
    assert_eq!(cut.2, first.2);
    assert_eq!(cut.3, first.3);
    assert_eq!(cut.1, first.1);
    let resized = build(moved, [130, 81])?;
    assert_ne!(resized.0, cut.0);
    assert_eq!(resized.1, first.1);
    moved.near_floor = 0.4;
    let lens_cut = build(moved, [130, 81])?;
    assert_ne!(lens_cut.0, resized.0);
    assert_eq!(lens_cut.1, first.1);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn temporal_history_reduces_static_subpixel_flicker() -> Result<()> {
    use crate::rhi::Backend;
    let world = World::demo();
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut extractor = crate::render::SceneExtractor::default();
    let mut sequence = Sequence::default();
    let mut settings = Settings::default();
    settings.select(Mode::Taa);
    let mut gpu = Backend::open()?;
    let mut raw_gpu = Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let mut samples: [Vec<Vec<u8>>; 2] = Default::default();
    for i in 0..20 {
        let mut s =
            extractor.snapshot(&world, Camera::default(), [173, 101], Default::default())?;
        sequence.assign(settings, &technique, &mut s);
        let graph = technique.build(&s)?;
        let mut raw = technique.build(&s)?;
        let resolve = raw
            .passes
            .iter()
            .position(|pass| pass.name == "Temporal AA resolve")
            .unwrap();
        let before = raw.passes[resolve].op.program().unwrap().bindings[3].0;
        raw.passes.truncate(resolve);
        let display = AcesToneMapAlgorithm.apply(&mut raw, &s, before);
        raw.set_output(display);
        let filtered = gpu.execute(graph.compile()?, &pool)?.pixels;
        let baseline = raw_gpu.execute(raw.compile()?, &pool)?.pixels;
        if i >= 8 {
            samples[0].push(baseline);
            samples[1].push(filtered);
        }
    }
    let change = |frames: &[Vec<u8>]| -> u64 {
        frames
            .windows(2)
            .map(|pair| {
                pair[0]
                    .iter()
                    .zip(&pair[1])
                    .map(|(&a, &b)| u64::from(a.abs_diff(b)))
                    .sum::<u64>()
            })
            .sum()
    };
    let raw = change(&samples[0]);
    let filtered = change(&samples[1]);
    println!("Accumulated RGB change: {raw} without history, {filtered} with TAA");
    assert!(filtered < raw * 4 / 5, "filtered={filtered}, raw={raw}");
    // Skip rendering the first frame after a cut. The following frame has
    // valid surface motion but must still reject the old GPU color generation.
    settings.reset();
    let mut cut = extractor.snapshot(&world, Camera::default(), [173, 101], Default::default())?;
    sequence.assign(settings, &technique, &mut cut);
    sequence.assign(settings, &technique, &mut cut);
    assert!(!cut.temporal.as_ref().unwrap().reset);
    let filtered = gpu
        .execute(technique.build(&cut)?.compile()?, &pool)?
        .pixels;
    let cold = raw_gpu
        .execute(technique.build(&cut)?.compile()?, &pool)?
        .pixels;
    assert_eq!(
        filtered, cold,
        "a skipped reset must reject stale TAA samples"
    );
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn visibility_motion_tracks_rigid_and_skinned_surfaces_and_rejects_disocclusion() -> Result<()> {
    use crate::{
        render::SceneExtractor,
        rhi::Backend,
        scene::{Entity, Instance, Mesh, Skin},
    };
    use glam::{Mat4, Vec3};

    let extent = [160, 100];
    let camera = Camera {
        near_floor: 0.,
        yaw: 0.,
        pitch: 0.,
        distance: 5.,
        target: Vec3::ZERO,
    };
    let pixels_per_unit = extent[1] as f32 * 0.5 / (25f32.to_radians().tan() * camera.distance);
    let offset = -0.5 * pixels_per_unit;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut gpu = Backend::open()?;
    let at = |bytes: &[u8], x: usize, y: usize| -> [u8; 4] {
        let start = 4 * (y * extent[0] as usize + x);
        bytes[start..start + 4].try_into().unwrap()
    };
    for skinned in [false, true] {
        let mut world = World::default();
        let mesh = world.spawn(Entity {
            mesh: Some(Arc::new(Mesh {
                positions: vec![
                    [-0.65, -0.8, 0.],
                    [0.65, -0.8, 0.],
                    [0.65, 0.8, 0.],
                    [-0.65, 0.8, 0.],
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                normals: vec![[0., 0., 1.]; 4],
                uv: vec![],
                joints: if skinned {
                    vec![[0; 4], [1, 0, 0, 0], [1, 0, 0, 0], [0; 4]]
                } else {
                    vec![]
                },
                weights: if skinned {
                    vec![[1., 0., 0., 0.]; 4]
                } else {
                    vec![]
                },
            })),
            ..Default::default()
        });
        let joint = world.spawn(Entity::default());
        let right_joint = world.spawn(Entity {
            parent: Some(joint),
            ..Default::default()
        });
        let skin = world.spawn(Entity {
            skin: Some(Box::new(Skin {
                joints: vec![joint, right_joint],
                inverse_bind: vec![Mat4::IDENTITY; 2],
            })),
            ..Default::default()
        });
        let object = world.spawn(Entity {
            instance: Some(Instance::new(mesh, None)),
            skin_binding: skinned.then_some(skin),
            ..Default::default()
        });
        let node = if skinned { joint } else { object };
        let mut extractor = SceneExtractor::default();
        let mut sequence = Sequence::default();
        let mut settings = Settings::default();
        let mut build = |world: &World, camera, settings| -> Result<FrameGraph> {
            let mut s = extractor.snapshot(world, camera, extent, Default::default())?;
            sequence.assign(settings, &technique, &mut s);
            technique.build(&s)
        };
        settings.select_view(DebugView::Motion);
        gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
        world.entities.get_mut(&node).unwrap().local = Mat4::from_translation(Vec3::X * 0.5);
        let result = gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
        let [_, green, red, _] = at(&result.pixels, 85, 50);
        let measured = (f32::from(red) / 255. - 0.5) * 32.;
        assert!(
            (measured - offset).abs() < 0.14 && green.abs_diff(128) <= 1,
            "wrong vector with skinned={skinned}: {measured}, {green}"
        );
        if skinned {
            assert!(
                result
                    .passes
                    .iter()
                    .any(|p| p.name == "GPU skin previous positions")
            );
        }

        settings.select_view(DebugView::Reprojection);
        world.entities.get_mut(&node).unwrap().local = Mat4::IDENTITY;
        gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
        world.entities.get_mut(&node).unwrap().local = Mat4::from_translation(Vec3::X * 0.5);
        let result = gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
        let magenta = [166, 13, 255, 255];
        assert_eq!(at(&result.pixels, 68, 50), magenta);
        assert_ne!(at(&result.pixels, 85, 50), magenta);

        // Execute through the NGX input adapter without invoking the proprietary runtime.
        settings.select_view(DebugView::Off);
        settings.select(Mode::Dlaa);
        let pack = |mut graph: FrameGraph| -> Result<_> {
            let (index, motion, output) = graph
                .passes
                .iter()
                .enumerate()
                .find_map(|(i, p)| {
                    if let Op::Dlss(eval) = &p.op {
                        Some((i, eval.motion, eval.output))
                    } else {
                        None
                    }
                })
                .unwrap();
            graph.passes.truncate(index);
            graph.truncate_resources(output.0);
            let readback = graph.resource(
                "NGX motion image readback",
                crate::rdg::Storage::Buffer {
                    bytes: (extent[0] * extent[1] * 4) as usize,
                    initial: None,
                },
            );
            graph.pass(
                "Copy NGX motion image for inspection",
                Op::ReadPixels {
                    image: motion,
                    buffer: readback,
                },
            );
            graph.set_output(readback);
            graph.compile()
        };
        world.entities.get_mut(&node).unwrap().local = Mat4::IDENTITY;
        gpu.execute(pack(build(&world, camera, settings)?)?, &pool)?;
        world.entities.get_mut(&node).unwrap().local = Mat4::from_translation(Vec3::X * 0.5);
        let packed_vector = |pixels: &[u8], x: usize, y: usize| {
            let [xl, xh, yl, yh] = at(pixels, x, y);
            [u16::from_le_bytes([xl, xh]), u16::from_le_bytes([yl, yh])]
                .map(|v| half::f16::from_bits(v).to_f32())
        };
        let result = gpu.execute(pack(build(&world, camera, settings)?)?, &pool)?;
        let [x, y] = packed_vector(&result.pixels, 85, 50);
        assert!(
            (x - offset).abs() < 0.02 && y.abs() < 0.02,
            "NGX input {x}, {y}"
        );
        if !skinned {
            let still = gpu.execute(pack(build(&world, camera, settings)?)?, &pool)?;
            assert_eq!(
                packed_vector(&still.pixels, 85, 50),
                [0.; 2],
                "jitter leaked into motion"
            );
            let translated = Camera {
                target: camera.target + Vec3::X * 0.5,
                ..camera
            };
            let result = gpu.execute(pack(build(&world, translated, settings)?)?, &pool)?;
            let [x, y] = packed_vector(&result.pixels, 80, 50);
            assert!(
                (x + offset).abs() < 0.03 && y.abs() < 0.02,
                "camera motion {x}, {y}"
            );
            let sky = packed_vector(&result.pixels, 20, 20);
            assert!(sky.iter().all(|v| v.abs() < 0.02), "sky parallax {sky:?}");
        } else {
            // Move only the right edge. Interior pixels must interpolate the
            // deformation across the quad, even though the instance is static.
            settings.select_view(DebugView::Motion);
            world.entities.get_mut(&joint).unwrap().local = Mat4::IDENTITY;
            gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
            world.entities.get_mut(&right_joint).unwrap().local =
                Mat4::from_translation(Vec3::X * 0.5);
            let result = gpu.execute(build(&world, camera, settings)?.compile()?, &pool)?;
            for x in [74, 86, 95] {
                let screen_x = x as f32 + 0.5 - extent[0] as f32 * 0.5;
                let original_x = (screen_x / pixels_per_unit - 0.25) * (1.3 / 1.8);
                let expected = original_x * pixels_per_unit - screen_x;
                let red = at(&result.pixels, x, 50)[2];
                let measured = (f32::from(red) / 255. - 0.5) * 32.;
                assert!(
                    (measured - expected).abs() < 0.14,
                    "two-bone deformation at {x}: {measured} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn dlss_graph_separates_render_and_output_extents() -> Result<()> {
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut view = Snapshot::new(
        &World::demo(),
        Camera::default(),
        [800, 500],
        Default::default(),
    )?;
    let mut settings = Settings::default();
    settings.select(Mode::Dlss);
    Sequence::default().assign(settings, &technique, &mut view);
    let mut graph = technique.build(&view)?;
    assert_eq!(graph.extent, [534, 334]);
    assert_eq!(graph.output_extent(), [800, 500]);
    let output = graph.present()?;
    let plan = graph.compile()?;
    let steps = plan.steps();
    let pass = |name| {
        steps
            .iter()
            .find(|step| plan.graph().passes[step.index].name == name)
            .unwrap()
    };
    let eval = pass("NVIDIA DLSS Quality");
    let prepare = pass("Prepare DLSS color and motion");
    assert!(
        prepare
            .parents
            .contains(&pass("Resolve visibility motion").index)
    );
    // DLSS input images are written directly via STORAGE_IMAGE (no WritePixels staging copies).
    assert!(eval.parents.contains(&prepare.index));
    assert!(!plan.graph().passes.iter().any(|p| {
        matches!(
            p.op,
            crate::rdg::Op::WritePixels { image, .. }
                if plan.graph().resources[image.0].0.starts_with("DLSS ")
        )
    }));
    // DLSS output image is read directly by tone_map_image.comp (no ReadPixels staging copy).
    assert!(
        !plan
            .graph()
            .passes
            .iter()
            .any(|p| matches!(p.op, crate::rdg::Op::ReadPixels { .. }))
    );
    assert!(
        pass("Tone map linear scene color")
            .parents
            .contains(&eval.index)
    );
    assert_eq!(
        plan.graph().resources[output.0].0,
        "Tone-mapped BGRA pixels"
    );
    Ok(())
}

#[test]
fn floating_origin_rebase_preserves_temporal_generation_key_and_correspondence() -> Result<()> {
    use crate::scene::{Entity, Instance, Material, World, regions::Proxy};
    use glam::{Mat4, Vec3};

    let mut world = World::default();
    let mesh = world.spawn(Entity {
        mesh: Some(Arc::new(crate::assets::primitives::cube())),
        ..Default::default()
    });
    let mat = world.spawn(Entity {
        material: Some(Box::new(Material::default())),
        ..Default::default()
    });
    let landmark = world.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(1030., 1., -510.)),
        instance: Some(Instance::new(mesh, Some(mat))),
        ..Default::default()
    });
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut settings = Settings::default();
    settings.select(Mode::Taa);
    let mut sequence = Sequence::default();

    let cam_before = Camera {
        target: Vec3::new(1030., 1., -510.),
        distance: 8.,
        pitch: 0.2,
        yaw: 0.4,
        near_floor: 0.1,
    };
    let mut snap1 = Snapshot::new(&world, cam_before, [128, 72], Default::default())?;
    snap1.region_origin = [0, 0];
    snap1.region_proxies = Arc::new(vec![crate::scene::regions::ProxyBlock::new(
        [0; 2],
        [Proxy {
            appearance: Default::default(),
            interest_cell: Some([1024., -512.]),
            id: (1u64 << 48) + 42,
            mesh: 1,
            model: Mat4::from_translation(Vec3::new(1028., 0., -508.)),
        }],
    )]);
    sequence.assign(settings, &technique, &mut snap1);
    let key_frame1 = snap1.temporal.as_ref().unwrap().generation_key();

    // Advance one stationary frame before rebasing so history is populated.
    let mut snap2 = Snapshot::new(&world, cam_before, [128, 72], Default::default())?;
    snap2.region_origin = [0, 0];
    snap2.region_proxies = snap1.region_proxies.clone();
    sequence.assign(settings, &technique, &mut snap2);
    assert_eq!(
        snap2.temporal.as_ref().unwrap().generation_key(),
        key_frame1
    );
    assert!(snap2.temporal.as_ref().unwrap().previous_scene.is_some());

    // Rebase floating origin by [32, -16] cells => shift = (1024, 0, -512).
    let shift = Vec3::new(1024., 0., -512.);
    sequence.rebase(shift);
    world.set_local(landmark, Mat4::from_translation(Vec3::new(6., 1., 2.)))?;
    let mut cam_after = cam_before;
    cam_after.target -= shift;
    let mut snap3 = Snapshot::new(&world, cam_after, [128, 72], Default::default())?;
    snap3.region_origin = [32, -16];
    snap3.region_proxies = snap1.region_proxies.clone();
    sequence.assign(settings, &technique, &mut snap3);
    let temporal = snap3.temporal.as_ref().unwrap();
    assert_eq!(
        temporal.generation_key(),
        key_frame1,
        "floating-origin rebase must preserve temporal generation_key so TAA/DLSS/ReSTIR/GI-1.2/Hair never flush"
    );
    assert!(
        !temporal.moved(landmark),
        "floating-origin rebase must not falsely flag stationary entities as moving/TEMPORAL_REACTIVE"
    );
    let prior_scene = temporal.previous_scene.as_ref().unwrap();
    let idx = prior_scene
        .instances
        .binary_search_by_key(&landmark, |i| i.id)
        .expect("rebased landmark history");
    assert!(
        prior_scene.instances[idx]
            .model
            .w_axis
            .truncate()
            .abs_diff_eq(Vec3::new(6., 1., 2.), 1e-5),
        "previous instance transform must sit in the rebased frame"
    );
    let prev_proxy = temporal
        .region_history((1u64 << 48) + 42, 1)?
        .previous_model;
    assert!(
        prev_proxy
            .expect("rebased proxy history")
            .w_axis
            .truncate()
            .abs_diff_eq(Vec3::new(4., 0., 4.), 1e-5),
        "previous regional proxy transform must sit in the rebased frame"
    );
    Ok(())
}

#[cfg(render_lab_ngx)]
#[test]
#[ignore = "requires the NVIDIA NGX runtime and an RTX Vulkan adapter"]
fn ngx_resolves_nonempty_color_at_native_and_scaled_extents() -> Result<()> {
    use crate::rhi::Backend;
    let mut device = Backend::open()?;
    if let Some(reason) = device.dlss_unavailable() {
        anyhow::bail!("DLSS unavailable: {reason}");
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let world = World::demo();
    let mut context = Sequence::default();
    let mut settings = Settings::default();
    for (mode, extent) in [
        (Mode::Dlss, [800, 500]),
        (Mode::Dlaa, [640, 400]),
        (Mode::Dlss, [641, 401]),
    ] {
        settings.select(mode);
        let reference = Snapshot::new(&world, Camera::default(), extent, Default::default())?;
        let reference = device.execute(technique.build(&reference)?.compile()?, &pool)?;
        let mut frame = None;
        for _ in 0..4 {
            let mut view = Snapshot::new(&world, Camera::default(), extent, Default::default())?;
            context.assign(settings, &technique, &mut view);
            let graph = technique.build(&view)?;
            frame = Some(device.execute(graph.compile()?, &pool)?);
        }
        let frame = frame.unwrap();
        let error: u64 = frame
            .pixels
            .chunks_exact(4)
            .zip(reference.pixels.chunks_exact(4))
            .map(|(a, b)| {
                (0..3)
                    .map(|channel| u64::from(a[channel].abs_diff(b[channel])))
                    .sum::<u64>()
            })
            .sum();
        let mae = error as f64 / (frame.pixels.len() / 4 * 3) as f64;
        assert!(
            mae < 12.,
            "{mode:?} at {extent:?} disagrees with native scene, RGB MAE {mae:.2}"
        );
        let colors = frame
            .pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[0..3] != frame.pixels[..3])
            .count();
        assert_eq!(frame.extent, extent);
        assert!(
            colors > 1000,
            "{mode:?} at {extent:?}: {colors} visible pixels"
        );
    }
    Ok(())
}

#[test]
fn freefly_pivot_distance_change_preserves_taa_history() -> Result<()> {
    let world = World::demo();
    let technique: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut seq = Sequence::default();
    let mut settings = Settings::default();
    settings.select(Mode::Taa);

    let mut cam_a = Camera::fit(&world)?;
    let eye = cam_a.eye();
    let dir = (cam_a.target - eye).normalize();
    // Change pivot distance by 4x while keeping the FreeFly camera eye & direction continuous.
    let mut cam_b = cam_a;
    cam_b.distance *= 4.0;
    cam_b.target = eye + dir * cam_b.distance;

    let mut s1 = Snapshot::new(&world, cam_a, [64, 64], Default::default())?;
    seq.assign(settings, &technique, &mut s1);
    assert!(s1.temporal.as_ref().unwrap().is_reset());
    let gen1 = s1.temporal.as_ref().unwrap().color_generation();

    cam_a.target += glam::Vec3::new(0.01, 0., 0.);
    let mut s2 = Snapshot::new(&world, cam_b, [64, 64], Default::default())?;
    seq.assign(settings, &technique, &mut s2);
    assert!(
        !s2.temporal.as_ref().unwrap().is_reset(),
        "FreeFly pivot distance change with identical eye must not reset TAA history"
    );
    assert_eq!(s2.temporal.as_ref().unwrap().color_generation(), gen1);
    Ok(())
}
