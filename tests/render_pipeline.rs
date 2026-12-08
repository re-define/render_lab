use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use image::{AnimationDecoder, codecs::gif::GifDecoder};
use render_lab::{
    console::Console,
    engine::{Edit, Engine, OffscreenView, System},
    rdg::{Access, Dispatch, Op, PassPhase, Resource, Shader, Storage},
    render::{
        Camera, Forward, FrameGraph, MaterialPrograms, SceneExtractor, Snapshot, Technique, post,
    },
    rhi::{Backend, Frame},
    scene::{Entity, Id, Shading, World},
};
use std::{
    fs,
    io::BufReader,
    process::Command,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

const SIZE: [u32; 2] = [160, 100];

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn prewarming_a_live_plan_avoids_first_use_pipeline_creation() -> Result<()> {
    let world = World::demo();
    let scene = Snapshot::new(&world, Camera::fit(&world)?, SIZE, Default::default())?;
    let plan = Forward::default().build(&scene)?.compile()?;
    let mut gpu = Backend::open()?;
    let tasks = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    assert!(gpu.prewarm_plan(&plan, &tasks)?.created > 0);
    assert_eq!(gpu.prewarm_plan(&plan, &tasks)?.created, 0);
    let frame = gpu.execute(plan, &tasks)?;
    assert_eq!(frame.profile.pipeline_creations, 0);
    assert!(frame.counters["PBR pixels"] > 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn gltf_alpha_modes_respect_texture_opacity_and_opaque_depth() -> Result<()> {
    use serde_json::json;
    let dir = tempfile::tempdir()?;
    let dir = dir.path();
    let positions: [f32; 9] = [-1., -1., 0., 1., -1., 0., 0., 1., 0.];
    let uv = [0.5_f32; 6];
    fs::write(
        dir.join("triangle.bin"),
        [bytemuck::bytes_of(&positions), bytemuck::bytes_of(&uv)].concat(),
    )?;
    image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 255, 255, 128]))
        .save(dir.join("alpha.png"))?;
    let render = |mode: &str, opacity: f32, front_z: f32| -> Result<[u8; 4]> {
        let document = json!({
            "asset": {"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0},{"mesh":1,"translation":[0,0,front_z]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]},
                      {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":1}]}],
            "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0,1,0,1],"metallicFactor":0}},
                         {"alphaMode":mode,"alphaCutoff":0.4,"pbrMetallicRoughness":{
                             "baseColorFactor":[1,0,0,opacity],"baseColorTexture":{"index":0},"metallicFactor":0}}],
            "textures":[{"source":0}], "images":[{"uri":"alpha.png"}],
            "buffers":[{"uri":"triangle.bin","byteLength":60}],
            "bufferViews":[{"buffer":0,"byteLength":36,"target":34962},{"buffer":0,"byteOffset":36,"byteLength":24,"target":34962}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
                         {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}]
        });
        let scene = dir.join("scene.gltf");
        let output = dir.join("frame.png");
        fs::write(&scene, serde_json::to_vec(&document)?)?;
        let run = Command::new(env!("CARGO_BIN_EXE_render-lab"))
            .arg("--scene")
            .arg(&scene)
            .arg("--capture")
            .arg(&output)
            .args(["--size", "64x64", "--warmup", "0", "--command", "post off"])
            .output()?;
        ensure!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        Ok(image::open(output)?.into_rgba8().get_pixel(32, 32).0)
    };
    let red = render("OPAQUE", 0.5, 0.2)?;
    let green = render("MASK", 0.5, 0.2)?;
    assert!(
        red[0] > red[1] && green[1] > green[0],
        "{red:?} / {green:?}"
    );
    assert_eq!(render("MASK", 1., 0.2)?, red);
    let blend = render("BLEND", 0.5, 0.2)?;
    assert!(
        green[0] < blend[0] && blend[0] < red[0] && red[1] < blend[1] && blend[1] < green[1],
        "background {green:?}, blended {blend:?}, opaque {red:?}"
    );
    assert_eq!(render("BLEND", 1., -0.2)?, green);
    Ok(())
}

fn add_diagnostic(frame: &mut FrameGraph) -> Resource {
    let resource = frame.input("Debug probe", vec![0x55; 16]);
    frame.pass("Read debug probe", Op::HostRead(resource));
    resource
}

fn check_window_export(mut frame: FrameGraph, raster: bool) -> Result<()> {
    let color = frame
        .products()
        .final_color
        .context("missing final color")?;
    assert_eq!(frame.products().visibility.is_some(), raster);
    assert_eq!(frame.products().depth.is_some(), raster);
    let diagnostic = add_diagnostic(&mut frame);
    assert_eq!(frame.present()?, color);
    let plan = frame.compile()?;
    let passes = &plan.graph().passes;
    assert!(
        passes
            .iter()
            .any(|p| matches!(p.op, Op::Present(r) if r == color))
    );
    assert!(
        passes
            .iter()
            .any(|p| matches!(p.op, Op::HostRead(r) if r == diagnostic))
    );
    assert!(
        !passes
            .iter()
            .any(|p| matches!(p.op, Op::HostRead(r) if r == color))
    );
    Ok(())
}

#[test]
fn forward_graph_and_frame_output_contracts_validate_before_execution() -> Result<()> {
    let world = World::demo();
    let snapshot = Snapshot::new(&world, Camera::fit(&world)?, SIZE, Default::default())?;
    let plan = Forward::default().build(&snapshot)?.compile()?;
    assert!(
        plan.graph()
            .passes
            .iter()
            .any(|p| p.name == "Classify visible pixels")
    );
    assert_eq!(
        plan.graph()
            .passes
            .iter()
            .filter(|p| p.name.starts_with("Shade "))
            .count(),
        2
    );
    check_window_export(Forward::default().build(&snapshot)?, true)?;

    let mut frame = FrameGraph::new(SIZE);
    add_diagnostic(&mut frame);
    assert!(frame.present().is_err());
    assert!(frame.compile().is_err());

    let mut frame = FrameGraph::new(SIZE);
    let undersized = add_diagnostic(&mut frame);
    frame.set_output(undersized);
    assert!(frame.compile().is_err());

    let mut frame = FrameGraph::new([1, 1]);
    let original = frame.input("original", vec![0; 16]);
    let replacement = frame.input("replacement", vec![1; 16]);
    frame.set_output(original);
    assert_eq!(frame.present()?, original);
    frame.set_output(replacement);
    assert!(frame.compile().is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn point_light_and_material_shader_edits_update_viewport_shading() -> Result<()> {
    let mut engine = Engine::new(World::demo(), Arc::new(Forward::default()))?;
    let mut console = Console::default();
    let position = engine.camera.eye();
    let created = console.execute(
        &mut engine,
        &[],
        &format!(
            "light point {} {} {} 180 30 1 0.18 0.04",
            position.x, position.y, position.z
        ),
    )?;
    let id = created.rsplit('#').next().unwrap();
    let mut gpu = Backend::open()?;
    let mut draw = |engine: &Engine| {
        let view = Snapshot::new(&engine.world, engine.camera, SIZE, Default::default())?;
        gpu.execute(engine.technique.build(&view)?.compile()?, &engine.tasks)
    };
    let lit = draw(&engine)?;
    assert!(
        console
            .execute(&mut engine, &[], &format!("light power {id} -1"))
            .is_err()
    );
    assert_eq!(lit.pixels, draw(&engine)?.pixels);
    console.execute(&mut engine, &[], &format!("light enable {id} off"))?;
    let dark = draw(&engine)?;
    let changed = lit
        .pixels
        .chunks_exact(4)
        .zip(dark.pixels.chunks_exact(4))
        .filter(|(bright, dim)| bright[2] > dim[2].saturating_add(8))
        .count();
    assert!(changed > 100, "{changed} pixels changed");
    console.execute(&mut engine, &[], &format!("light enable {id} on"))?;
    console.execute(&mut engine, &[], &format!("light move {id} 999 999 999"))?;
    assert_eq!(dark.pixels, draw(&engine)?.pixels);

    // Custom material program registration and material bin switching.
    let mut world = World::demo();
    let mut extract = SceneExtractor::default();
    let mut materials = Arc::<MaterialPrograms>::default();
    let pool = engine.tasks.clone();
    drop(engine);
    let mut view = |world: &World, materials| {
        extract.snapshot(world, Camera::default(), [160, 101], materials)
    };
    let mut draw_view = |s: &Snapshot| gpu.execute(Forward::default().build(s)?.compile()?, &pool);
    let first = draw_view(&view(&world, materials.clone())?)?;
    let n = first.counters["PBR pixels"] + first.counters["Toon pixels"];
    assert!(first.counters["PBR pixels"] > 0 && first.counters["Toon pixels"] > 0);
    for m in world
        .entities
        .values_mut()
        .filter_map(|e| e.material.as_mut())
    {
        m.shading = Shading::Toon;
    }
    let toon = draw_view(&view(&world, materials.clone())?)?;
    assert_eq!(toon.counters["PBR pixels"], 0);
    assert_eq!(toon.counters["Toon pixels"], n);
    assert_ne!(first.pixels, toon.pixels);
    let ink = Shading::Custom("test.ink".into());
    for m in world
        .entities
        .values_mut()
        .filter_map(|e| e.material.as_mut())
    {
        m.shading = ink.clone();
    }
    assert!(
        Forward::default()
            .build(&view(&world, materials.clone())?)
            .is_err()
    );
    let key = Arc::make_mut(&mut materials).register(
        "test.ink",
        include_bytes!(concat!(env!("OUT_DIR"), "/toon.comp.spv")),
    )?;
    assert_eq!(key, ink);
    let plugin = draw_view(&view(&world, materials)?)?;
    assert_eq!(plugin.counters["test.ink"], n);
    assert_eq!(plugin.counters["Toon pixels"], 0);
    assert_eq!(plugin.pixels, toon.pixels);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn threaded_gpu_frame_resize_and_dead_pass_culling() -> Result<()> {
    let mut e = Engine::new(World::demo(), Arc::new(Forward::default()))?;
    let mut console = Console::default();
    assert!(
        console
            .execute(&mut e, &[], "memory idle")?
            .contains("first frame")
    );
    console.execute(&mut e, &[], "pause")?;
    assert!(console.ui.paused);
    console.execute(&mut e, &[], "rdg")?;
    assert!(!console.ui.show_graph);
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("console round trip.json");
    console.execute(&mut e, &[], &format!("save \"{}\"", path.display()))?;
    console.execute(&mut e, &[], &format!("load \"{}\"", path.display()))?;
    assert!(console.execute(&mut e, &[], "stats")?.contains("entities"));
    assert!(console.execute(&mut e, &[], "typo").is_err());
    for extent in [[160, 100], [180, 110], [180, 110]] {
        assert!(e.tick(0.016, extent)?);
        let start = Instant::now();
        let f = loop {
            if let Some(r) = e.take_frame() {
                break r.map_err(anyhow::Error::msg)?;
            }
            assert!(start.elapsed() < Duration::from_secs(10));
            thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(f.pixels.len(), extent[0] as usize * extent[1] as usize * 4);
        assert!(
            f.pixels
                .chunks_exact(4)
                .filter(|p| *p != &f.pixels[..4])
                .count()
                > 100
        );
        assert!(f.passes.iter().all(|p| p.ms >= 0.));
        assert_eq!(
            e.last_memory().unwrap().submission,
            f.memory.managed.submission
        );
        for mode in ["idle", "alloc", "driver"] {
            let summary =
                console.execute(&mut e, &[], &format!("memory {mode} resource descriptor"))?;
            assert!(
                summary.contains("Resource descriptor heap") && summary.contains("last growth")
            );
        }
        assert!(f.counters["PBR pixels"] > 0 && f.counters["Toon pixels"] > 0);
    }
    let tasks = e.tasks.clone();
    drop(e);

    let mut gpu = Backend::open()?;
    let mut frame = FrameGraph::new([1, 1]);
    let unused = frame.resource(
        "unobserved payload",
        Storage::Buffer {
            bytes: 512 << 20,
            initial: None,
        },
    );
    frame.pass(
        "unobserved producer",
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(&[]),
                bindings: vec![(unused, Access::ComputeWrite)],
                push: vec![],
            },
            groups: [1; 3],
        },
    );
    let out = frame.input("color", vec![10, 20, 30, 255]);
    frame.set_output(out);
    let result = gpu.execute(frame.compile()?, &tasks)?;
    assert_eq!(result.pixels, [10, 20, 30, 255]);
    assert_eq!(result.profile.culled_passes, 1);
    assert_eq!(result.profile.pipeline_creations, 0);
    assert!(result.memory.device_local_bytes + result.memory.nonlocal_bytes < 512 << 20);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4, mesh shaders and a hardware ray tracing pipeline"]
fn raster_and_ray_capture_export_the_same_pixels_with_extra_readbacks() -> Result<()> {
    let mut gpu = Backend::open()?;
    let tasks = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut rt_demo = World::demo();
    rt_demo.spawn(Entity {
        components: [("lab.rays.view".into(), "hardware".into())].into(),
        ..Default::default()
    });
    for (world, raster) in [(World::demo(), true), (rt_demo, false)] {
        let camera = Camera::fit(&world)?;
        let mut view = Snapshot::new(&world, camera, SIZE, Default::default())?;
        view.ray_caps = gpu.ray_capabilities();
        let forward = Forward::default();
        check_window_export(forward.build(&view)?, raster)?;
        let reference = gpu.execute(forward.build(&view)?.compile()?, &tasks)?;
        let mut frame = forward.build(&view)?;
        let color = frame
            .products()
            .final_color
            .context("missing capture color")?;
        let diagnostic = add_diagnostic(&mut frame);
        let plan = frame.compile()?;
        for resource in [color, diagnostic] {
            assert!(
                plan.graph()
                    .passes
                    .iter()
                    .any(|p| matches!(p.op, Op::HostRead(r) if r == resource))
            );
        }
        let captured = gpu.execute(plan, &tasks)?;
        assert_eq!(captured.extent, SIZE);
        assert_eq!(captured.pixels.len(), (SIZE[0] * SIZE[1] * 4) as usize);
        assert!(
            captured
                .pixels
                .chunks_exact(4)
                .any(|pixel| pixel != &captured.pixels[..4])
        );
        assert_eq!(captured.pixels, reference.pixels);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn mixed_lighting_combines_material_bins_and_keeps_live_scene_on_failed_load() -> Result<()> {
    let mut mixed_world = render_lab::experiments::restir::scene::scene()?;
    for entity in mixed_world.entities.values_mut() {
        if let Some(material) = &mut entity.material {
            match entity.name.as_str() {
                "Blue ceramic" | "Iron oxide" => material.shading = Shading::Toon,
                "Ivory" => {
                    material.shading = Shading::Pbr;
                    material.roughness = 0.22;
                    material.metallic = 0.0;
                }
                "Teal ceramic" => {
                    material.shading = Shading::Pbr;
                    material.roughness = 0.14;
                    material.metallic = 1.0;
                }
                _ => material.shading = Shading::Pbr,
            }
        }
    }
    mixed_world.spawn(Entity {
        name: "Environment light settings".into(),
        components: [(
            render_lab::render::ibl::SETTING.into(),
            serde_json::json!({
                "exposure": -4., "yaw": 0., "sky": false, "view": "combined",
            }),
        )]
        .into(),
        ..Default::default()
    });
    mixed_world.validate()?;
    let mut engine = render_lab::experiments::open(mixed_world)?;
    Console::default().execute(&mut engine, &[], "ibl sky on")?;
    let world = engine.world.clone();
    let technique = engine.technique.clone();
    let camera = engine.camera.eye();
    let mut invalid = (*world).clone();
    let env = invalid
        .entities
        .values_mut()
        .find_map(|entity| entity.components.get_mut(render_lab::render::ibl::SETTING))
        .unwrap();
    *env = serde_json::json!("invalid environment settings");
    assert!(render_lab::experiments::replace(&mut engine, invalid).is_err());
    assert!(Arc::ptr_eq(&engine.world, &world));
    assert!(Arc::ptr_eq(&engine.technique, &technique));
    assert_eq!(engine.camera.eye(), camera);

    let mut extractor = SceneExtractor::from_registry(render_lab::experiments::snapshot_registry());
    let snapshot = extractor.snapshot(&world, engine.camera, SIZE, engine.materials.clone())?;
    let mut gpu = Backend::open()?;
    let frame = gpu.execute(technique.build(&snapshot)?.compile()?, &engine.tasks)?;
    assert!(frame.passes.iter().any(|p| p.phase == PassPhase::Denoise));
    assert!(frame.passes.iter().any(|p| p.phase == PassPhase::Lighting));
    assert!(frame.passes.iter().any(|p| p.phase == PassPhase::Shade));
    assert!(frame.counters["PBR pixels"] > 0 && frame.counters["Toon pixels"] > 0);
    let tonemap = frame
        .passes
        .iter()
        .position(|p| p.name == "Tone map linear scene color")
        .unwrap();
    assert_eq!(
        frame
            .passes
            .iter()
            .filter(|p| p.name.starts_with("Tone map"))
            .count(),
        1
    );
    assert!(
        frame.passes[..tonemap]
            .iter()
            .any(|p| p.name.contains("ReSTIR"))
    );
    let sky = frame
        .passes
        .iter()
        .position(|p| p.name == "Environment backdrop")
        .unwrap();
    assert!(frame.passes[tonemap].parents.contains(&sky));
    assert!(
        frame
            .pixels
            .chunks_exact(4)
            .any(|p| p != &frame.pixels[..4])
    );
    Console::default().execute(&mut engine, &[], "ibl ev 0")?;
    let brighter = extractor.snapshot(
        &engine.world,
        engine.camera,
        snapshot.extent,
        engine.materials.clone(),
    )?;
    let brighter = gpu.execute(technique.build(&brighter)?.compile()?, &engine.tasks)?;
    let sky_row = |data: &[u8]| {
        data[..160 * 4]
            .chunks_exact(4)
            .flat_map(|pixel| &pixel[..3])
            .map(|&channel| u32::from(channel))
            .sum::<u32>()
    };
    assert!(sky_row(&brighter.pixels) > sky_row(&frame.pixels));

    let mut variants = Vec::new();
    let saved = tempfile::tempdir()?;
    let path = saved.path().join("lighting.scene");
    for (remove, expected_direct) in [
        (render_lab::render::ibl::SETTING, true),
        (render_lab::experiments::restir::SETTING, false),
    ] {
        let mut candidate = (*world).clone();
        for entity in candidate.entities.values_mut() {
            entity.components.remove(remove);
        }
        candidate.save(&path)?;
        let restored = World::load(&path)?;
        assert!(restored.first_raw_component(remove).is_none());
        render_lab::experiments::replace(&mut engine, restored)?;
        let view = extractor.snapshot(
            &engine.world,
            snapshot.camera,
            snapshot.extent,
            engine.materials.clone(),
        )?;
        let image = gpu.execute(engine.technique.build(&view)?.compile()?, &engine.tasks)?;
        assert_eq!(
            image
                .passes
                .iter()
                .any(|pass| pass.phase == PassPhase::Denoise),
            expected_direct
        );
        assert!(image.counters["PBR pixels"] > 0 && image.counters["Toon pixels"] > 0);
        assert_ne!(image.pixels, frame.pixels);
        variants.push(image.pixels);
    }
    assert_ne!(variants[0], variants[1]);
    Ok(())
}

struct Lift(Id);
impl System for Lift {
    fn update(&self, world: &World, dt: f32) -> Result<Edit> {
        let id = self.0;
        let moved = Mat4::from_translation(Vec3::Y * dt) * world.entities[&id].local;
        Ok(Box::new(move |world| world.set_local(id, moved).unwrap()))
    }
}

fn offscreen_camera(secondary: bool, step: usize) -> Camera {
    Camera {
        yaw: if secondary {
            -0.7 - 0.021 * step as f32
        } else {
            0.2 + 0.015 * step as f32
        },
        pitch: if secondary { 0.4 } else { 0.15 },
        ..Camera::default()
    }
}

fn wait_frame(engine: &Engine, secondary: bool) -> Result<Frame> {
    let start = Instant::now();
    loop {
        let result = if secondary {
            engine.take_secondary_frame()
        } else {
            engine.take_frame()
        };
        if let Some(result) = result {
            return result.map_err(anyhow::Error::msg);
        }
        ensure!(
            start.elapsed() < Duration::from_secs(30),
            "offscreen frame timed out"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

type PixelSequence = Vec<Vec<u8>>;

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn headless_ticks_keep_shading_and_temporal_work_without_pixel_readback() -> Result<()> {
    let mut engine = Engine::new(World::demo(), Arc::new(Forward::default()))?;
    engine.select_post(post::Mode::Taa)?;
    engine.set_ordered_completions(true);
    for _ in 0..8 {
        engine.tick_headless(1. / 60., SIZE)?;
    }
    for id in 1..=8 {
        let frame = wait_frame(&engine, false)?;
        let p = &frame.profile;
        assert_eq!((p.tick_id, p.snapshot_id, p.submission_id), (id, id, id));
        assert_eq!(p.skipped_render_ticks, 0);
        assert!(frame.pixels.is_empty() && frame.presentation.is_none());
        assert_eq!(
            (p.wsi_transitions, p.wsi_binary_pairs, p.output_readback_ms),
            (0, 0, 0.)
        );
        assert!(frame.counters["PBR pixels"] > 0);
        assert!(frame.passes.iter().any(|p| p.name == "Temporal AA resolve"));
        assert!(frame.passes.iter().any(|p| p.name == "Export final color"));
    }
    assert!(engine.tick(1. / 60., SIZE)?);
    let captured = wait_frame(&engine, false)?;
    assert_eq!(captured.pixels.len(), (SIZE[0] * SIZE[1] * 4) as usize);
    Ok(())
}

fn run_camera_sequence(
    primary_is_second_camera: bool,
    paired: bool,
) -> Result<(PixelSequence, PixelSequence)> {
    const DT: f32 = 1. / 60.;
    const FRAMES: usize = 6;
    let world = World::demo();
    let (&id, specimen) = world
        .entities
        .iter()
        .find(|(_, e)| e.instance.is_some())
        .context("demo specimen")?;
    let start_height = specimen.local.w_axis.y;
    let mut engine = Engine::new(world, Arc::new(Forward::default()))?;
    engine.schedule.add_system(Arc::new(Lift(id)));
    engine.select_post(post::Mode::Taa)?;
    let mut frames = (Vec::new(), Vec::new());
    for step in 0..FRAMES {
        engine.camera = offscreen_camera(primary_is_second_camera, step);
        let secondary = paired.then_some(OffscreenView {
            camera: offscreen_camera(true, step),
            extent: SIZE,
            post: engine.post,
        });
        ensure!(
            engine.tick_with_view(DT, SIZE, secondary)?,
            "unexpected admission skip"
        );
        let height = engine.world.entities[&id].local.w_axis.y;
        ensure!(
            (height - start_height - DT * (step + 1) as f32).abs() < 1e-5,
            "simulation did not advance exactly once"
        );
        let primary = wait_frame(&engine, false)?;
        ensure!(primary.sequence == step as u64 + 1 && !primary.first_profile.secondary_view);
        ensure!(primary.profile.tick_id == (step + 1) as u64 && primary.profile.extract_ms > 0.);
        ensure!(
            primary
                .passes
                .iter()
                .any(|p| p.name == "Temporal AA resolve")
        );
        ensure!(primary.pixels.len() == (SIZE[0] * SIZE[1] * 4) as usize);
        if paired {
            let second = wait_frame(&engine, true)?;
            ensure!(second.sequence == step as u64 + 1 && second.first_profile.secondary_view);
            ensure!(
                second.profile.snapshot_id == primary.profile.snapshot_id
                    && second.profile.tick_id == primary.profile.tick_id
                    && second.profile.extract_ms == 0.,
                "secondary view extracted another snapshot"
            );
            ensure!(
                second.pixels != primary.pixels,
                "camera paths produced identical frames"
            );
            frames.1.push(second.pixels);
        }
        frames.0.push(primary.pixels);
    }
    Ok(frames)
}

#[test]
#[ignore = "requires Vulkan 1.4 descriptor heaps and mesh shaders"]
fn two_cameras_share_a_tick_and_match_their_own_taa_histories() -> Result<()> {
    let (first, _) = run_camera_sequence(false, false)?;
    let (second, _) = run_camera_sequence(true, false)?;
    let (paired_first, paired_second) = run_camera_sequence(false, true)?;
    for (camera, expected, actual) in [
        ("main", first, paired_first),
        ("offscreen", second, paired_second),
    ] {
        for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
            ensure!(
                a == b,
                "{camera} TAA frame {i} differs in {} pixels",
                a.chunks_exact(4)
                    .zip(b.chunks_exact(4))
                    .filter(|(x, y)| x != y)
                    .count()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan and FFmpeg with GIF and H.264 encoders"]
fn fixed_step_recording_exports_both_formats() -> Result<()> {
    let output = tempfile::tempdir()?;
    let gif = output.path().join("preview.gif");
    let mp4 = output.path().join("preview.mp4");
    let result = Command::new(env!("CARGO_BIN_EXE_render-lab"))
        .args(["--duration", "0.3", "--fps", "10", "--record"])
        .arg(&gif)
        .arg("--record")
        .arg(&mp4)
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let frames = GifDecoder::new(BufReader::new(fs::File::open(gif)?))?
        .into_frames()
        .collect_frames()?;
    assert_eq!(frames.len(), 3);
    for frame in frames {
        assert_eq!(frame.buffer().dimensions(), (800, 500));
        assert_eq!(frame.delay().numer_denom_ms(), (100, 1));
    }
    assert_eq!(fs::read(mp4)?.get(4..8), Some(b"ftyp".as_slice()));
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn all_light_kinds_render_analytically_and_with_restir_ray_traced_shadows() -> Result<()> {
    use render_lab::scene::{Instance, Light, Material, Mesh};

    let quad = |half_x: f32, half_z: f32| Mesh {
        positions: vec![
            [-half_x, 0., -half_z],
            [half_x, 0., -half_z],
            [half_x, 0., half_z],
            [-half_x, 0., half_z],
        ],
        normals: vec![[0., 1., 0.]; 4],
        uv: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
        indices: vec![0, 2, 1, 0, 3, 2],
        ..Default::default()
    };
    let base_world = |with_blocker: bool| -> Result<World> {
        let mut world = World::default();
        let floor_mesh = world.spawn(Entity {
            name: "Floor mesh".into(),
            mesh: Some(Arc::new(quad(12., 12.))),
            ..Default::default()
        });
        let mat = world.spawn(Entity {
            name: "Matte floor".into(),
            material: Some(Box::new(Material {
                shading: Shading::Pbr,
                base_color: [0.8, 0.8, 0.8, 1.0],
                metallic: 0.0,
                roughness: 0.55,
                ..Default::default()
            })),
            ..Default::default()
        });
        world.spawn(Entity {
            name: "Floor".into(),
            instance: Some(Instance::new(floor_mesh, Some(mat))),
            ..Default::default()
        });
        if with_blocker {
            let blocker_mesh = world.spawn(Entity {
                name: "Blocker mesh".into(),
                mesh: Some(Arc::new(quad(1.1, 2.0))),
                ..Default::default()
            });
            world.spawn(Entity {
                name: "Blocker".into(),
                local: Mat4::from_translation(Vec3::new(1.5, 1.2, 0.)),
                instance: Some(Instance::new(blocker_mesh, Some(mat))),
                ..Default::default()
            });
        }
        Ok(world)
    };
    let cam = Camera {
        target: Vec3::ZERO,
        yaw: 0.,
        pitch: 1.56,
        distance: 8.5,
        ..Camera::default()
    };
    let mut gpu = Backend::open()?;
    let tasks = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let pixel_rgb = |pixels: &[u8], x: u32, y: u32| -> [u32; 3] {
        let i = ((y * SIZE[0] + x) * 4) as usize;
        // Display surface is BGRA8.
        [
            u32::from(pixels[i + 2]),
            u32::from(pixels[i + 1]),
            u32::from(pixels[i]),
        ]
    };
    let luma = |rgb: [u32; 3]| rgb[0] + rgb[1] + rgb[2];
    let render_forward = |gpu: &mut Backend, light: Light, local: Mat4| -> Result<Vec<u8>> {
        let mut world = base_world(false)?;
        world.spawn(Entity {
            name: "Test light".into(),
            local,
            light: Some(Box::new(light)),
            ..Default::default()
        });
        world.validate()?;
        let snap = Snapshot::new(&world, cam, SIZE, Default::default())?;
        let frame = gpu.execute(Forward::default().build(&snap)?.compile()?, &tasks)?;
        Ok(frame.pixels)
    };

    // 1. Spot light: bright inside cone center, near ambient outside outer cone.
    let spot_px = render_forward(
        &mut gpu,
        Light::spot([1., 1., 1.], 45., 15., 8., 16.).with_radius(0.1),
        Light::placed(Vec3::new(0., 3.0, 0.), Vec3::NEG_Y)?,
    )?;
    let spot_center = luma(pixel_rgb(&spot_px, 80, 50));
    let spot_outer = luma(pixel_rgb(&spot_px, 12, 50));
    ensure!(
        spot_center > spot_outer + 150,
        "spot center {spot_center} should be much brighter than outside-cone {spot_outer}"
    );

    // 2. RectArea light: one-sided facing away stays dark, facing down & two-sided facing away illuminate.
    let rect_away = luma(pixel_rgb(
        &render_forward(
            &mut gpu,
            Light::rect_area([1., 1., 1.], 10., 2.5, 2.0, 15.),
            Light::placed(Vec3::new(0., 2.5, 0.), Vec3::Y)?,
        )?,
        80,
        50,
    ));
    let rect_down = luma(pixel_rgb(
        &render_forward(
            &mut gpu,
            Light::rect_area([1., 1., 1.], 10., 2.5, 2.0, 15.),
            Light::placed(Vec3::new(0., 2.5, 0.), Vec3::NEG_Y)?,
        )?,
        80,
        50,
    ));
    let rect_two_sided = luma(pixel_rgb(
        &render_forward(
            &mut gpu,
            Light::rect_area([1., 1., 1.], 10., 2.5, 2.0, 15.).with_two_sided(true),
            Light::placed(Vec3::new(0., 2.5, 0.), Vec3::Y)?,
        )?,
        80,
        50,
    ));
    ensure!(
        rect_down > rect_away + 150 && rect_two_sided > rect_away + 150,
        "rect one-sided away={rect_away}, down={rect_down}, two_sided={rect_two_sided}"
    );

    // 3. DiskArea, TubeArea, and Sphere lights all illuminate brightly above ambient.
    let disk_center = luma(pixel_rgb(
        &render_forward(
            &mut gpu,
            Light::disk_area([1., 0.95, 0.9], 14., 1.0, 15.),
            Light::placed(Vec3::new(0., 2.5, 0.), Vec3::NEG_Y)?,
        )?,
        80,
        50,
    ));
    ensure!(
        disk_center > rect_away + 150,
        "disk center {disk_center} vs ambient {rect_away}"
    );

    let tube_px = render_forward(
        &mut gpu,
        Light::tube_area([1., 1., 1.], 8., 6.0, 0.08, 16.),
        Mat4::from_translation(Vec3::new(0., 2.0, 0.)) * Light::aiming_axis(Vec3::X)?,
    )?;
    let tube_center = luma(pixel_rgb(&tube_px, 80, 50));
    let tube_along_x = luma(pixel_rgb(&tube_px, 35, 50));
    let tube_off_z = luma(pixel_rgb(&tube_px, 80, 6));
    ensure!(
        tube_center > rect_away + 150 && tube_along_x > tube_off_z + 20,
        "tube center={tube_center}, along_x={tube_along_x}, off_z={tube_off_z}"
    );

    let sphere_center = luma(pixel_rgb(
        &render_forward(
            &mut gpu,
            Light::sphere([1., 0.95, 0.9], 35., 16., 0.5),
            Mat4::from_translation(Vec3::new(0., 2.5, 0.)),
        )?,
        80,
        50,
    ));
    ensure!(
        sphere_center > rect_away + 150,
        "sphere center {sphere_center} vs ambient {rect_away}"
    );

    // 4. Hemisphere light: sky=blue, ground=red; flipping up axis swaps dominant channel.
    let hemi_up = pixel_rgb(
        &render_forward(
            &mut gpu,
            Light::hemisphere([0.1, 0.2, 1.0], [1.0, 0.1, 0.1], 1.5),
            Light::aiming_up(Vec3::Y)?,
        )?,
        80,
        50,
    );
    let hemi_down = pixel_rgb(
        &render_forward(
            &mut gpu,
            Light::hemisphere([0.1, 0.2, 1.0], [1.0, 0.1, 0.1], 1.5),
            Light::aiming_up(Vec3::NEG_Y)?,
        )?,
        80,
        50,
    );
    ensure!(
        hemi_up[2] > hemi_up[0] + 60 && hemi_down[0] > hemi_down[2] + 60,
        "hemisphere up={hemi_up:?}, down={hemi_down:?}"
    );

    // 5. ReSTIR DI ray-traced soft shadows for RectArea, DiskArea, TubeArea, Sphere, Spot, and Hemisphere.
    let restir_cfg = render_lab::render::lighting::restir::Settings {
        light_source: render_lab::render::lighting::restir::LightSource::Scene,
        sampling: render_lab::render::lighting::restir::Sampling::Reference,
        denoise: render_lab::render::lighting::denoise::Denoise::Off,
        reference_samples: 32,
        ..Default::default()
    };
    let restir_world = |light: Light, xf: Mat4| -> Result<World> {
        let mut world = base_world(true)?;
        world.spawn(Entity {
            name: "ReSTIR".into(),
            components: [(
                render_lab::render::lighting::restir::SETTING.into(),
                serde_json::to_value(restir_cfg)?,
            )]
            .into(),
            ..Default::default()
        });
        world.spawn(Entity {
            name: "Ray light".into(),
            local: xf,
            light: Some(Box::new(light)),
            ..Default::default()
        });
        world.validate()?;
        Ok(world)
    };

    let offset_pos = Vec3::new(3.0, 2.4, 0.);
    let restir_cases = [
        (
            "rect",
            Light::rect_area([1., 1., 1.], 16., 1.4, 1.4, 20.),
            Light::placed(offset_pos, Vec3::NEG_Y)?,
        ),
        (
            "disk",
            Light::disk_area([1., 1., 1.], 20., 0.8, 20.),
            Light::placed(offset_pos, Vec3::NEG_Y)?,
        ),
        (
            "tube",
            Light::tube_area([1., 1., 1.], 14., 2.2, 0.1, 20.),
            Mat4::from_translation(offset_pos) * Light::aiming_axis(Vec3::Z)?,
        ),
        (
            "sphere",
            Light::sphere([1., 1., 1.], 45., 20., 0.35),
            Mat4::from_translation(offset_pos),
        ),
        (
            "spot",
            Light::spot([1., 1., 1.], 55., 20., 35., 65.).with_radius(0.15),
            Light::placed(offset_pos, Vec3::new(-0.5, -1.0, 0.))?,
        ),
    ];
    let mut engine = Engine::open(restir_world(restir_cases[0].1, restir_cases[0].2)?)?;
    for (idx, (label, light, xf)) in restir_cases.into_iter().enumerate() {
        if idx > 0 {
            engine.replace_world(restir_world(light, xf)?)?;
        }
        let mut extractor = SceneExtractor::default();
        let snap = extractor.snapshot(&engine.world, cam, SIZE, engine.materials.clone())?;
        let frame = gpu.execute(engine.technique.build(&snap)?.compile()?, &tasks)?;
        let shadowed = luma(pixel_rgb(&frame.pixels, 80, 50));
        let lit = luma(pixel_rgb(&frame.pixels, 132, 50));
        ensure!(
            lit > shadowed + 30,
            "ReSTIR {label} expected unoccluded ({lit}) brighter than shadowed ({shadowed})"
        );
    }

    // Hemisphere ray-traced occlusion under ReSTIR.
    engine.replace_world(restir_world(
        Light::hemisphere([0.2, 0.4, 1.0], [0.3, 0.2, 0.1], 1.5),
        Mat4::IDENTITY,
    )?)?;
    let mut extractor = SceneExtractor::default();
    let snap = extractor.snapshot(&engine.world, cam, SIZE, engine.materials.clone())?;
    let hemi_rt = gpu.execute(engine.technique.build(&snap)?.compile()?, &tasks)?;
    let sky_open = pixel_rgb(&hemi_rt.pixels, 25, 50);
    ensure!(
        sky_open[2] > sky_open[0] + 20,
        "ReSTIR hemisphere open sky pixel should be blue-tinted: {sky_open:?}"
    );
    Ok(())
}
