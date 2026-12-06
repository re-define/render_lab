use super::*;
use crate::{
    render::{Camera, Forward, SceneExtractor, Snapshot, Technique},
    scene::{Entity, Instance, Light, Material, Mesh, Shading, Texture, World},
};
use windows_sys::Win32::{System::LibraryLoader::GetModuleHandleW, UI::WindowsAndMessaging::*};

struct HiddenWindow(isize);
impl HiddenWindow {
    fn open([width, height]: [u32; 2]) -> Result<Self> {
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                windows_sys::w!("STATIC"),
                std::ptr::null(),
                WS_POPUP,
                0,
                0,
                width as i32,
                height as i32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                GetModuleHandleW(std::ptr::null()),
                std::ptr::null(),
            )
        };
        ensure!(!hwnd.is_null(), "hidden test window unavailable");
        Ok(Self(hwnd as isize))
    }
}
impl Drop for HiddenWindow {
    fn drop(&mut self) {
        unsafe {
            DestroyWindow(self.0 as _);
        }
    }
}

fn synthetic_world() -> World {
    let mut world = World::default();
    let mesh = world.spawn(Entity {
        name: "Test quad".into(),
        mesh: Some(Arc::new(Mesh {
            positions: vec![
                [-0.9, -0.9, 0.],
                [0.9, -0.9, 0.],
                [0.9, 0.9, 0.],
                [-0.9, 0.9, 0.],
            ],
            normals: vec![[0., 0., 1.]; 4],
            uv: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
            indices: vec![0, 1, 2, 0, 2, 3],
            joints: vec![],
            weights: vec![],
        })),
        ..Default::default()
    });
    let tex = world.spawn(Entity {
        texture: Some(Arc::new(Texture {
            width: 8,
            height: 8,
            rgba: [210, 140, 80, 255].repeat(64),
        })),
        ..Default::default()
    });
    let mat = world.spawn(Entity {
        material: Some(Box::new(Material {
            base_color: [1., 1., 1., 1.],
            roughness: 0.4,
            metallic: 0.1,
            shading: Shading::Pbr,
            texture: Some(tex),
            ..Default::default()
        })),
        ..Default::default()
    });
    world.spawn(Entity {
        instance: Some(Instance::new(mesh, Some(mat))),
        ..Default::default()
    });
    world.spawn(Entity {
        local: glam::Mat4::from_rotation_x(-0.6),
        light: Some(Box::new(Light::directional([1., 1., 1.], 3.0))),
        ..Default::default()
    });
    world
}

#[test]
#[ignore = "requires Win32 Vulkan WSI"]
fn presents_and_resizes_with_optional_frame_capture() -> Result<()> {
    let owner = HiddenWindow::open([160, 100])?;
    let window = owner.0 as windows_sys::Win32::Foundation::HWND;
    let mut gpu = Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let world = Arc::new(World::demo());
    let mut extraction = SceneExtractor::default();
    let forward = Forward::default();
    for (extent, capture) in [([160, 100], false), ([193, 121], true), ([193, 121], false)] {
        unsafe {
            SetWindowPos(
                window,
                std::ptr::null_mut(),
                0,
                0,
                extent[0] as _,
                extent[1] as _,
                SWP_NOMOVE | SWP_NOACTIVATE | SWP_NOZORDER,
            );
        }
        let view = extraction.snapshot(&world, Camera::fit(&world)?, extent, Default::default())?;
        let mut graph = forward.build(&view)?;
        let output = graph.present()?;
        if capture {
            graph.pass("Capture recording", crate::rdg::Op::HostRead(output));
        }
        let diagnostic = graph.input("Diagnostic words", vec![0x55; 16]);
        graph.pass(
            "Read diagnostic after selecting output",
            crate::rdg::Op::HostRead(diagnostic),
        );
        let frame = gpu.execute_to(graph.compile()?, &pool, Some(WindowHandle::win32(owner.0)))?;
        let target = gpu.slots[0].resources[output.0].buffer();
        assert_eq!(target.prefer_host_cached, capture);
        assert!(
            !gpu.slots[0].resources[diagnostic.0]
                .buffer()
                .prefer_host_cached
        );
        let surface = gpu.surface.as_ref().unwrap();
        assert_eq!(surface.extent, extent);
        assert!(!surface.chain.is_null());
        if capture {
            let memory = &gpu.gpu.memory;
            let required =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let cached = required | vk::MemoryPropertyFlags::HOST_CACHED;
            let bits =
                unsafe { gpu.gpu.dev.get_buffer_memory_requirements(target.raw) }.memory_type_bits;
            let cached_available = (0..memory.memory_type_count).any(|ty| {
                bits & (1 << ty) != 0
                    && memory.memory_types[ty as usize]
                        .property_flags
                        .contains(cached)
            });
            let actual = memory.memory_types[target.allocation.memory_type as usize].property_flags;
            assert!(actual.contains(required));
            assert_eq!(actual.contains(cached), cached_available);
            assert_eq!(frame.pixels.len(), (extent[0] * extent[1] * 4) as usize);
            assert!(
                frame
                    .pixels
                    .chunks_exact(4)
                    .any(|p| p != &frame.pixels[..4])
            );
        } else {
            assert!(frame.pixels.is_empty());
            assert_eq!(frame.profile.output_readback_ms, 0.);
        }
        let active: std::collections::BTreeSet<_> =
            frame.passes.iter().map(|p| p.batch.queue).collect();
        assert_eq!(frame.profile.physical_queues, active.len());
        assert!(frame.profile.physical_queues <= frame.profile.physical_queue_limit);
        assert_eq!(frame.profile.wsi_transitions, 2);
        assert!(frame.profile.resource_barriers >= frame.profile.barrier_calls);
        assert_eq!(frame.profile.timeline_signals, frame.submissions);
        assert!(frame.profile.recording_workers > 0);
        if frame.profile.physical_queues > 1 {
            assert!(frame.profile.timeline_waits > 0);
        }

        let modes = unsafe {
            gpu.gpu
                .instance()
                .get_physical_device_surface_present_modes_khr(gpu.gpu.physical, surface.surface)?
        };
        assert_eq!(
            surface.mode,
            if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else {
                vk::PresentModeKHR::FIFO
            }
        );
        assert!(frame.counters["PBR pixels"] > 0 && frame.counters["Toon pixels"] > 0);
    }

    let resident_scene = synthetic_world();
    let tech: Arc<dyn Technique> = Arc::new(Forward::default());
    let mut resident_extract = SceneExtractor::default();
    let mut taa_seq = crate::render::post::Sequence::default();
    let mut taa_settings = crate::render::post::Settings::default();
    taa_settings.select(crate::render::post::Mode::Taa);
    for _ in 0..2 {
        let mut snapshot = resident_extract.snapshot(
            &resident_scene,
            Camera::fit(&resident_scene)?,
            [193, 121],
            Default::default(),
        )?;
        taa_seq.assign(taa_settings, &tech, &mut snapshot);
        let mut graph = tech.build(&snapshot)?;
        graph.present()?;
        assert!(
            gpu.enqueue(graph.compile()?, &pool, WindowHandle::win32(owner.0))?
                .is_none()
        );
    }
    // Frame slots may occupy the same committed heap. Their writable ranges must be disjoint.
    let scratch = |slot: usize| {
        gpu.slots[slot]
            .resources
            .iter()
            .filter_map(|r| match r {
                super::super::Physical::Range(range)
                    if range.buffer.class == super::super::Class::Transient =>
                {
                    Some((range.buffer.raw, range.offset..range.offset + range.size))
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let a = scratch(gpu.pending[0].slot);
    let b = scratch(gpu.pending[1].slot);
    for (buffer, range) in &a {
        for (other, span) in &b {
            assert!(buffer != other || range.end <= span.start || span.end <= range.start);
        }
    }
    let first = gpu.retire_next().unwrap()?;
    let second = gpu.retire_next().unwrap()?;
    assert_eq!(first.profile.frames_in_flight, 1);
    assert_eq!(second.profile.frames_in_flight, 2);
    assert!(first.profile.resident_upload_bytes > 0);
    assert_eq!(second.profile.resident_upload_bytes, 0);
    let first_live = &first.memory.managed;
    let second_live = &second.memory.managed;
    let asset_bytes = |m: &crate::rhi::ManagedMemory| m.device_local.asset + m.nonlocal.asset;
    let transient_bytes =
        |m: &crate::rhi::ManagedMemory| m.device_local.transient + m.nonlocal.transient;
    assert!(asset_bytes(first_live) > 0);
    // Previous scenes can finish retiring between these two submissions. The new
    // frame must keep its assets live without growing the resident set or re-uploading.
    assert!(asset_bytes(second_live) > 0 && asset_bytes(second_live) <= asset_bytes(first_live));
    assert!(transient_bytes(first_live) > 0 && transient_bytes(second_live) > 0);
    assert!(second_live.peak_device_local_bytes >= second_live.device_local.total());
    assert_eq!(second.sequence, first.sequence + 1);
    assert!(second.profile.timeline_waits > first.profile.timeline_waits);
    assert!(second.pixels.is_empty());

    if gpu.ray_capabilities().pipeline {
        let mut rt_world = synthetic_world();
        rt_world.spawn(Entity {
            components: [(crate::render::accel::VIEW.into(), "hardware".into())].into(),
            ..Default::default()
        });
        let mut view = Snapshot::new(
            &rt_world,
            Camera::fit(&rt_world)?,
            [193, 121],
            Default::default(),
        )?;
        view.ray_caps = gpu.ray_capabilities();
        for index in 0..2 {
            let mut g = forward.build(&view)?;
            if index == 1 {
                for p in &mut g.passes {
                    if matches!(p.op, Op::BuildBlas { .. }) {
                        p.queue = Queue::Graphics;
                    }
                }
            }
            let output = g.present()?;
            g.pass("Capture static BLAS sharing", Op::HostRead(output));
            assert!(
                gpu.enqueue(g.compile()?, &pool, WindowHandle::win32(owner.0))?
                    .is_none()
            );
        }
        let first = gpu.retire_next().unwrap()?;
        let second = gpu.retire_next().unwrap()?;
        assert!(first.profile.acceleration_builds > 1);
        assert_eq!(
            second.profile.acceleration_builds, 1,
            "the second slot builds just its TLAS"
        );
        assert_eq!(second.profile.frames_in_flight, 2);
        assert_eq!(first.pixels, second.pixels);
    }
    drop(gpu);
    compare_resident_updates(owner.0, &pool)?;
    preserve_pending_capture_on_budget_failure(owner.0, &pool)
}

#[test]
#[ignore = "requires Win32 Vulkan WSI"]
fn scratch_slots_reorder_drop_grow_and_shrink_across_in_flight_frames() -> Result<()> {
    use crate::render::FrameGraph;
    let extent = [193, 121];
    let owner = HiddenWindow::open(extent)?;
    let mut backend = Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let image = Storage::Image(ImageDesc::new([1, 1], ImageFormat::Rgba32Float));
    let mut addresses = [[0u64; 3]; 2];
    for (stage, requested) in [1024, 900, 0, 700, 5000, 4096].into_iter().enumerate() {
        for frame in 0..2 {
            let mut graph = FrameGraph::new(extent);
            let value = (stage * 2 + frame + 1) as u32;
            let src = graph.input("input words", value.to_le_bytes().repeat(4));
            let a = if stage == 0 {
                Some(graph.scratch_buffer("Caster faces", 7, requested))
            } else {
                None
            };
            let b = graph.scratch_buffer("Caster faces", 9, 768);
            let a = a.or_else(|| {
                (requested > 0).then(|| graph.scratch_buffer("Caster faces", 7, requested))
            });
            let unused_header = (stage == 1).then(|| graph.input("optional header", vec![0; 16]));
            let output = graph.input(
                "pixels",
                vec![0; extent[0] as usize * extent[1] as usize * 4],
            );
            let intermediate = graph.resource("copy image", image.clone());
            graph.pass(
                "upload",
                Op::WritePixels {
                    image: intermediate,
                    buffer: src,
                },
            );
            for work in a.into_iter().chain([b]) {
                graph.pass(
                    "write scratch",
                    Op::ReadPixels {
                        image: intermediate,
                        buffer: work,
                    },
                );
                graph.pass(
                    "read scratch",
                    Op::WritePixels {
                        image: intermediate,
                        buffer: work,
                    },
                );
            }
            graph.pass(
                "copy result",
                Op::ReadPixels {
                    image: intermediate,
                    buffer: output,
                },
            );
            graph.pass(
                "result",
                Op::Counters {
                    buffer: output,
                    first: 0,
                    labels: vec!["scratch value"],
                },
            );
            graph.set_output(output);
            graph.present()?;
            assert!(
                backend
                    .enqueue(graph.compile()?, &pool, WindowHandle::win32(owner.0))?
                    .is_none()
            );
            let submission = backend.pending.back().unwrap();
            let index = submission.slot;
            let memory = &submission.managed;
            let committed = memory.device_local.total() + memory.nonlocal.total();
            let binding_bytes: u64 = memory
                .purposes
                .iter()
                .map(|p| p.bindings.allocated_bytes - p.bindings.freed_bytes)
                .sum();
            assert_eq!(
                binding_bytes + memory.device_local.pool_free + memory.nonlocal.pool_free,
                committed
            );
            assert_eq!(
                memory
                    .purposes
                    .iter()
                    .map(|p| p.driver.allocations)
                    .sum::<u64>(),
                memory.activity.allocations
            );
            assert_eq!(
                memory.purposes.iter().map(|p| p.driver.frees).sum::<u64>(),
                memory.activity.frees
            );
            assert_eq!(
                memory
                    .purposes
                    .iter()
                    .map(|p| p.driver.allocated_bytes - p.driver.freed_bytes)
                    .sum::<u64>(),
                committed
            );
            let slot = &backend.slots[index];
            if let Some(header) = unused_header {
                assert!(matches!(slot.resources[header.0], Physical::Vacant));
            }
            for (column, resource) in [a, Some(b), Some(output)].into_iter().enumerate() {
                let Some(resource) = resource else { continue };
                let addr = slot.resources[resource.0].address();
                if column == 0 {
                    // Transfer-only scratch buffers skip shader descriptor heap slots.
                    assert_eq!(slot.descriptor_slots[resource.0], u32::MAX);
                    assert_ne!(addr, 0);
                }
                addresses[index][column] = addr;
            }
        }
        assert_ne!(addresses[0][0], addresses[1][0]);
        for frame in 0..2 {
            let result = backend.retire_next().unwrap()?;
            assert_eq!(
                result.counters["scratch value"],
                (2 * stage + frame + 1) as u64
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Win32 Vulkan WSI"]
fn texture_asset_versions_isolate_in_flight_texels_and_reuse_retired_allocations() -> Result<()> {
    use crate::{rdg::rows::Rows, render::FrameGraph};
    let extent = [96, 64];
    let window = HiddenWindow::open(extent)?;
    let mut gpu = Backend::open()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut texels: Vec<u32> = (0..2049).map(|i| 0xff007700 | i).collect();
    let changed = 1024;
    let mut a = Rows::words();
    a.resize_words(texels.len());
    a.write_words(0, bytemuck::cast_slice(&texels));
    let mut b = a.clone();
    b.write_words(changed, &0xff553311u32.to_le_bytes());
    let mut c = b.clone();
    c.write_words(changed, &0xff2266aau32.to_le_bytes());
    let enqueue = |gpu: &mut Backend, rows: &Rows| -> Result<(Option<Frame>, u64)> {
        let mut g = FrameGraph::new(extent);
        let atlas = g.asset_table("Editable texels", rows, true);
        g.material.material_atlas = Some(atlas);
        let output = g.input(
            "Sampled texels",
            vec![0; (extent[0] * extent[1] * 4) as usize],
        );
        let words = (rows.bytes() / 4) as u32;
        g.pass(
            "Sample the submitted texture version",
            Op::Compute {
                program: Dispatch {
                    shader: Shader::Compute(include_bytes!(concat!(
                        env!("OUT_DIR"),
                        "/surface_tail.comp.spv"
                    ))),
                    bindings: vec![
                        (atlas, Access::ComputeRead),
                        (output, Access::ComputeReadWrite),
                    ],
                    push: bytemuck::bytes_of(&[0, words]).to_vec(),
                },
                groups: [words.div_ceil(64), 1, 1],
            },
        );
        g.set_output(output);
        g.present()?;
        g.pass("Capture texels for this submission", Op::HostRead(output));
        let completed = gpu.enqueue(g.compile()?, &pool, WindowHandle::win32(window.0))?;
        let slot = gpu.pending.back().unwrap().slot;
        Ok((
            completed,
            gpu.slots[slot].resources[atlas.0].buffer().address,
        ))
    };
    let verify = |frame: Frame, expected: &[u32], uploaded: usize| {
        let source: &[u8] = bytemuck::cast_slice(expected);
        assert_eq!(&frame.pixels[..source.len()], source);
        assert_eq!(frame.profile.atlas_upload_bytes, uploaded as u64);
        assert_eq!(frame.profile.resident_upload_bytes, uploaded as u64);
        frame.sequence
    };
    let (none, address_a) = enqueue(&mut gpu, &a)?;
    assert!(none.is_none());
    let (none, address_a2) = enqueue(&mut gpu, &a)?;
    assert!(none.is_none());
    assert_eq!(
        address_a, address_a2,
        "same version must share across slots"
    );
    let (first_a, address_b) = enqueue(&mut gpu, &b)?;
    let first = verify(
        first_a.expect("retire first A to make room for B"),
        &texels,
        a.bytes(),
    );
    assert_ne!(address_b, address_a, "second A is still in flight");
    assert_eq!(gpu.pending.len(), 2);
    let second_a = gpu.retire_next().unwrap()?;
    assert_eq!(verify(second_a, &texels, 0), first + 1);

    let (none, address_c) = enqueue(&mut gpu, &c)?;
    assert!(none.is_none());
    assert_eq!(
        address_c, address_a,
        "the retired A buffer can accept C's sparse edit"
    );
    texels[changed] = 0xff553311;
    assert_eq!(
        verify(gpu.retire_next().unwrap()?, &texels, b.bytes()),
        first + 2
    );
    let (none, address_c2) = enqueue(&mut gpu, &c)?;
    assert!(none.is_none());
    assert_eq!(address_c, address_c2);
    texels[changed] = 0xff2266aa;
    assert_eq!(verify(gpu.retire_next().unwrap()?, &texels, 4), first + 3);
    assert_eq!(verify(gpu.retire_next().unwrap()?, &texels, 0), first + 4);
    assert!(gpu.retire_next().is_none());
    Ok(())
}

/// Budget exhaustion while preparing the next slot must leave a submitted recording retrievable.
fn preserve_pending_capture_on_budget_failure(hwnd: isize, pool: &rayon::ThreadPool) -> Result<()> {
    let mut backend = Backend::open()?;
    let world = World::demo();
    let camera = Camera::fit(&world)?;
    let mut extractor = SceneExtractor::default();
    let mut plan = |extent| {
        let view = extractor.snapshot(&world, camera, extent, Default::default())?;
        let mut graph = Forward::default().build(&view)?;
        let output = graph.present()?;
        graph.pass("Capture recording", crate::rdg::Op::HostRead(output));
        graph.compile()
    };

    let original = [193, 121];
    // Start the small view under a constrained budget. Otherwise the default heap can
    // legitimately fit both view sizes without requesting any more device memory.
    let initial = backend
        .gpu
        .allocator
        .lock()
        .unwrap()
        .stats
        .device_local
        .total();
    let budget = initial + (64 << 20);
    backend.set_device_local_budget(Some(budget))?;
    let reference = backend.execute_to(plan(original)?, pool, Some(WindowHandle::win32(hwnd)))?;
    assert!(reference.counters["PBR pixels"] > 0 && reference.counters["Toon pixels"] > 0);
    // The HDR buffer for this view alone requires 96 MiB.
    let larger = [3072, 2048];
    let mut sequence = reference.sequence;
    for submitted in [1, 2] {
        for _ in 0..submitted {
            assert!(
                backend
                    .enqueue(plan(original)?, pool, WindowHandle::win32(hwnd))?
                    .is_none()
            );
        }
        let cap = backend
            .gpu
            .allocator
            .lock()
            .unwrap()
            .stats
            .device_local
            .total();
        backend.set_device_local_budget(Some(cap))?;
        let rejected = backend
            .enqueue(plan(larger)?, pool, WindowHandle::win32(hwnd))
            .err()
            .context("expected larger attachments to exceed budget")?;
        assert!(
            format!("{rejected:#}").contains("device-local budget exceeded"),
            "{rejected:#}"
        );
        for _ in 0..submitted {
            let pending = backend
                .retire_next()
                .context("budget rejection discarded submitted capture")??;
            sequence += 1;
            assert_eq!(pending.sequence, sequence);
            assert_eq!(pending.extent, original);
            assert_eq!(pending.pixels.len(), 193 * 121 * 4);
            assert_eq!(pending.pixels, reference.pixels);
            assert_eq!(pending.counters, reference.counters);
        }
        assert!(backend.retire_next().is_none());
        backend.set_device_local_budget(Some(budget))?;
    }
    backend.set_device_local_budget(None)?;

    unsafe {
        ensure!(
            SetWindowPos(
                hwnd as _,
                std::ptr::null_mut(),
                0,
                0,
                larger[0] as _,
                larger[1] as _,
                SWP_NOMOVE | SWP_NOACTIVATE | SWP_NOZORDER
            ) != 0,
            "could not resize test viewport"
        );
    }
    assert!(
        backend
            .enqueue(plan(larger)?, pool, WindowHandle::win32(hwnd))?
            .is_none()
    );
    let resumed = backend
        .retire_next()
        .context("missing recovered capture")??;
    assert_eq!(resumed.sequence, sequence + 1);
    assert_eq!(resumed.extent, larger);
    assert_eq!(resumed.pixels.len(), (larger[0] * larger[1] * 4) as usize);
    assert!(resumed.counters["PBR pixels"] > 0 && resumed.counters["Toon pixels"] > 0);
    Ok(())
}

/// Keep two real WSI submissions outstanding. Extract the intermediate transform without
/// rendering it; B's matrix and C's changed material must both survive when the slot is reused.
fn compare_resident_updates(hwnd: isize, pool: &rayon::ThreadPool) -> Result<()> {
    use crate::render::post::{Mode, Sequence, Settings};
    let initial = World::demo();
    let camera = Camera::fit(&initial)?;
    let (&rigid, _) = initial
        .entities
        .iter()
        .find(|(_, e)| e.instance.as_ref().is_some_and(|i| !i.outline))
        .unwrap();
    let material = initial.entities[&rigid]
        .instance
        .as_ref()
        .unwrap()
        .material
        .unwrap();
    let start = initial.entities[&rigid].local;
    let mut reference = vec![];
    for synchronous in [true, false] {
        let mut device = Backend::open()?;
        let technique: Arc<dyn Technique> = Arc::new(Forward::default());
        let mut extraction = SceneExtractor::default();
        let mut sequence = Sequence::default();
        let mut settings = Settings::default();
        settings.select(Mode::Taa);
        let mut world = initial.clone();
        let programs = Arc::default();
        let mut images = vec![];
        for step in 0..6 {
            if step == 2 {
                world.set_local(
                    rigid,
                    glam::Mat4::from_translation(glam::Vec3::X * 0.55) * start,
                )?;
                let _skipped =
                    extraction.snapshot(&world, camera, [193, 121], Arc::clone(&programs))?;
                let mut m = (**world.entities[&material].material.as_ref().unwrap()).clone();
                m.shading = Shading::Toon;
                m.base_color = [0.13, 0.95, 0.14, 1.];
                world.set_material(material, m)?;
            }
            if step == 4 {
                world.set_local(rigid, start)?;
            }
            let mut snapshot =
                extraction.snapshot(&world, camera, [193, 121], Arc::clone(&programs))?;
            sequence.assign(settings, &technique, &mut snapshot);
            if step == 2 {
                assert!(snapshot.temporal.as_ref().unwrap().moved(rigid));
            }
            let mut g = technique.build(&snapshot)?;
            let output = g.present()?;
            g.pass("Capture resident updates", crate::rdg::Op::HostRead(output));
            if synchronous {
                let f = device.execute_to(g.compile()?, pool, Some(WindowHandle::win32(hwnd)))?;
                if step >= 2 {
                    assert_eq!(f.counters["PBR pixels"], 0);
                }
                images.push(f.pixels);
            } else {
                assert!(
                    device
                        .enqueue(g.compile()?, pool, WindowHandle::win32(hwnd))?
                        .is_none()
                );
                if step % 2 == 1 {
                    for _ in 0..2 {
                        let f = device.retire_next().unwrap()?;
                        if step >= 3 {
                            assert_eq!(f.counters["PBR pixels"], 0);
                        }
                        images.push(f.pixels);
                    }
                }
            }
        }
        assert_ne!(images[1], images[2]);
        if synchronous {
            reference = images;
        } else {
            assert_eq!(images, reference);
        }
    }
    Ok(())
}
